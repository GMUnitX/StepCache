"""本地 torch 引擎适配器（transformers 模型，CPU/GPU/MPS）。

这是离线测试与小型部署用的适配器：加载一个 Hugging Face 因果语言模型，
逐 token 解码并返回真实的 top-K logprobs。它没有 vLLM 的连续批处理——
每个请求串行前向——但完整实现了适配器契约（提交/流式消费/中止/
前缀缓存模拟/停止串），因此 StepCache 的全部编排逻辑都能在没有 vLLM
的环境中端到端验证。

前缀缓存：维护最近若干条 (完整 token 序列 → KV cache) 的映射；重提请求
时按最长前缀复用 KV，只前向新增 token，并报告 reuse 数量。这让
“中止+重提”路径的开销行为与 vLLM 对齐。
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import EngineConfig
from ..errors import EngineError
from ..sampling import Sampler, make_generator, topk_logprob_dict
from ..utils import (
    IncrementalDecoder,
    find_stop_string,
    max_positions_of,
    parameter_device,
    resolve_torch_device,
)
from .base import AdapterChunk, AdapterSampling, EngineAdapter, RequestHandle

LOGGER = logging.getLogger("stepcache")

_MAX_PREFIX_CACHE_ENTRIES = 16


def _resolve_local_dtype(requested: str, device: str):
    mapping = {
        "auto": None,  # 由设备决定
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float64": torch.float64,
    }
    if requested != "auto":
        if requested not in mapping or mapping[requested] is None:  # pragma: no cover
            raise EngineError(f"本地引擎不支持 dtype {requested!r}")
        return mapping[requested]
    device = device.lower()
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def _cache_seq_len(past) -> Optional[int]:
    if past is None:
        return 0
    getter = getattr(past, "get_seq_length", None)
    if callable(getter):
        try:
            return int(getter())
        except Exception:  # pragma: no cover
            pass
    try:  # legacy tuple cache
        return int(past[0][0].shape[-2])
    except Exception:  # pragma: no cover
        return None


class _LocalRequest(RequestHandle):
    """本地引擎的一个请求（自带 KV cache 与采样状态）。"""

    def __init__(
        self,
        adapter: "LocalEngineAdapter",
        prompt_ids: List[int],
        sampling: AdapterSampling,
        request_id: str,
    ) -> None:
        self.adapter = adapter
        self._request_id = request_id
        self.prompt_ids = list(prompt_ids)
        self.sampling = sampling
        self.ctx: List[int] = list(prompt_ids)
        self.next_position = len(prompt_ids)
        self.past: Any = None
        self.logits: Optional[torch.Tensor] = None
        self.finished = False
        self.aborted = False
        self.emitted = 0  # 已输出的生成 token 数
        self.generated_count = 0  # 已生成的生成 token 数（含预取未输出）
        self.prefix_reuse_tokens = 0
        self.decoder = IncrementalDecoder(adapter.tokenizer, skip_special_tokens=True)
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = False
        self._prefilled = False
        self._lock = asyncio.Lock()

    @property
    def request_id(self) -> str:
        return self._request_id

    # ------------------------------------------------------------------ 提交后的执行

    async def _run(self) -> None:
        """独立任务：驱动该请求直到结束（支持被 abort 打断）。"""
        try:
            if not self._prefilled:
                await self._prefill()
            if self.aborted:
                await self._queue.put(AdapterChunk(finish_reason="abort"))
                return
            budget = int(self.sampling.max_tokens)
            if budget <= 0:
                await self._queue.put(AdapterChunk(finish_reason="length"))
                return
            first_chunk = True
            while self.generated_count < budget and not self.aborted:
                chunk = await self._step()
                if chunk is not None:
                    if first_chunk:
                        chunk.prefix_cache_reuse_tokens = self.prefix_reuse_tokens
                        first_chunk = False
                    await self._queue.put(chunk)
                    # 未满队列的 put 不会向事件循环让步；每个 token 后强制
                    # yield 一次，模拟真实引擎的流式调度，保证编排器能在
                    # 步骤边界处介入（中止/暂扣）。
                    await asyncio.sleep(0)
                    if chunk.finish_reason is not None:
                        return
            if self.aborted:
                await self._queue.put(AdapterChunk(finish_reason="abort"))
            else:
                await self._queue.put(AdapterChunk(finish_reason="length"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.error("本地引擎请求 %s 失败: %s", self._request_id, exc)
            try:
                await self._queue.put(AdapterChunk(finish_reason="error"))
            except Exception:  # pragma: no cover
                pass

    async def _prefill(self) -> None:
        self._prefilled = True
        adapter = self.adapter
        ids = self.prompt_ids
        if not ids:
            raise EngineError("prompt_token_ids 不能为空")
        reuse = 0
        past = None
        start = 0
        cached = adapter._longest_prefix_cache(ids)
        if cached is not None:
            cached_ids, cached_past = cached
            past = cached_past
            start = len(cached_ids)
            reuse = start
        device = adapter._input_device
        if start < len(ids):
            outputs = adapter._forward(
                torch.tensor([ids[start:]], dtype=torch.long, device=device),
                past,
                position_start=start,
            )
            past = outputs.past_key_values
            self.logits = outputs.logits[0, -1].float()
        else:
            # 完整前缀命中（不会发生：_longest_prefix_cache 跳过全长匹配），
            # 防御性兜底：转发最后一个 token 以取得 logits。
            outputs = adapter._forward(
                torch.tensor([ids[-1:]], dtype=torch.long, device=device),
                past,
                position_start=len(ids) - 1,
            )
            past = outputs.past_key_values
            self.logits = outputs.logits[0, -1].float()
        self.past = past
        self.prefix_reuse_tokens = reuse
        # 记录前缀缓存（浅层 KV 由 deep-copy 隔离，见 _remember_prefix）。
        adapter._remember_prefix(ids, past)

    async def _step(self) -> Optional[AdapterChunk]:
        adapter = self.adapter
        device = adapter._input_device
        with torch.inference_mode():
            token = adapter._sampler.sample(
                self.logits, self.ctx, self._generator
            )

        self.ctx.append(token)
        self.generated_count += 1
        outputs = adapter._forward(
            torch.tensor([[token]], dtype=torch.long, device=device),
            self.past,
            capture_hidden_states=False,
            position_start=self.next_position,
        )
        self.past = outputs.past_key_values
        self.next_position += 1
        self.logits = outputs.logits[0, -1].float()

        lp = topk_logprob_dict(
            outputs.logits[0, -1], self.sampling.logprobs, token
        )
        # 与 vLLM 一致：EOS / stop_token_ids 的 token 计入输出
        # （skip_special_tokens 解码下不可见），finish_reason=stop。
        stop_ids = set(self.sampling.stop_token_ids) | adapter._eos_token_ids
        if token in stop_ids:
            return AdapterChunk(
                token_ids=[token], logprobs=[lp], finish_reason="stop"
            )
        # 本地引擎的停止串检测：出现即结束（文本裁剪由编排层统一完成，
        # 与 vLLM include_stop_str_in_output=False 的行为在最终文本上一致）。
        if self.sampling.stop:
            self.decoder.update(self.ctx[len(self.prompt_ids):])
            hit = find_stop_string(self.decoder.text, self.sampling.stop)
            if hit is not None:
                return AdapterChunk(
                    token_ids=[token], logprobs=[lp], finish_reason="stop"
                )
        return AdapterChunk(token_ids=[token], logprobs=[lp])

    @property
    def _generator(self):
        return self.adapter._generator_for(self._request_id)

    # ------------------------------------------------------------------ 句柄接口

    async def next_chunk(self) -> Optional[AdapterChunk]:
        if self._closed:
            return None
        chunk = await self._queue.get()
        if chunk.finish_reason is not None:
            self._closed = True
        return chunk

    async def abort(self) -> None:
        if self._closed:
            return
        self.aborted = True
        # 任务会在下一步检查 aborted 并投递结束批次。
        try:
            task = self.adapter._tasks.get(self._request_id)
            if task is not None and not task.done():
                # 不直接 cancel（保证结束批次投递），依靠 aborted 标志。
                pass
        except Exception:  # pragma: no cover
            pass


class LocalEngineAdapter(EngineAdapter):
    """本地 transformers 引擎适配器。

    支持直接注入已加载的 ``model`` / ``tokenizer``（离线测试常用），注入后
    ``engine.model`` 仅为标识信息。
    """

    def __init__(
        self,
        engine_cfg: EngineConfig,
        *,
        sampling_cfg=None,
        model=None,
        tokenizer=None,
    ) -> None:
        self.cfg = engine_cfg
        self._sampling_cfg = sampling_cfg
        self._tokenizer = tokenizer
        self.model = model
        self._injected = model is not None
        self._input_device = torch.device("cpu")
        self._max_model_len = 2048
        self._eos_token_ids: set[int] = set()
        self._sampler: Optional[Sampler] = None
        self._generators: Dict[str, Optional[torch.Generator]] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._requests: Dict[str, _LocalRequest] = {}
        self._prefix_cache: Dict[tuple, Any] = {}
        self._prefix_order: List[tuple] = []
        self._closed = False

    # tokenizer 以类级 property 暴露（满足 EngineAdapter 的抽象属性）。
    @property
    def tokenizer(self):
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value) -> None:
        self._tokenizer = value

    # ------------------------------------------------------------------ 生命周期

    async def start(self) -> None:
        if self.model is not None:
            self._finalize_from_model()
            return
        if not self.cfg.model:
            raise EngineError("本地引擎需要 engine.model（模型名或本地目录）")
        cfg = self.cfg
        if cfg.torch_threads:
            torch.set_num_threads(int(cfg.torch_threads))
        device = resolve_torch_device(cfg.device)
        dtype = _resolve_local_dtype(cfg.dtype, device)
        load_kwargs: Dict[str, Any] = dict(cfg.kwargs)
        load_kwargs.setdefault("trust_remote_code", cfg.trust_remote_code)
        try:
            import accelerate  # noqa: F401

            load_kwargs.setdefault("low_cpu_mem_usage", True)
        except ImportError:
            pass
        try:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model, dtype=dtype, **load_kwargs
            )
        except TypeError as exc:
            if "dtype" not in str(exc).lower():  # pragma: no cover
                raise
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model, torch_dtype=dtype, **load_kwargs
            )
        if "device_map" not in load_kwargs:
            model = model.to(device)
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model,
            trust_remote_code=cfg.trust_remote_code,
            use_fast=True,
        )
        self._finalize_from_model()

    def _finalize_from_model(self) -> None:
        """从（加载或注入的）模型推导设备/上下文上限/EOS；幂等。"""
        model = self.model
        assert model is not None and self.tokenizer is not None
        model.eval()
        try:
            model.config.use_cache = True
        except Exception:  # pragma: no cover
            pass
        self._input_device = parameter_device(model)
        self._max_model_len = int(
            self.cfg.max_model_len or max_positions_of(model) or 2048
        )
        if self._sampler is None:
            self._sampler = (
                Sampler(self._sampling_cfg) if self._sampling_cfg else None
            )
        if not self._eos_token_ids:
            eos_values = [
                getattr(self.tokenizer, "eos_token_id", None),
                getattr(
                    getattr(model, "generation_config", None), "eos_token_id", None
                ),
            ]
            for value in eos_values:
                if value is None:
                    continue
                if isinstance(value, (list, tuple, set)):
                    self._eos_token_ids.update(int(v) for v in value)
                else:
                    self._eos_token_ids.add(int(value))

    # ------------------------------------------------------------------ 属性

    @property
    def model_device(self) -> str:
        return str(self._input_device)

    @property
    def max_model_len(self) -> int:
        return self._max_model_len

    @property
    def engine_kind(self) -> str:
        return "local"

    @property
    def engine_version(self) -> Optional[str]:
        try:
            import transformers

            return transformers.__version__
        except Exception:  # pragma: no cover
            return None

    # ------------------------------------------------------------------ 前向

    def _forward(
        self,
        input_ids: torch.Tensor,
        past,
        *,
        position_start: int,
        capture_hidden_states: bool = False,
    ):
        n = int(input_ids.shape[-1])
        if n <= 0:
            raise EngineError("input_ids 不能为空")
        total = int(position_start) + n
        device = input_ids.device
        cache_len = _cache_seq_len(past)
        mask_len = total if cache_len is None else cache_len + n
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "past_key_values": past,
            "use_cache": True,
            "attention_mask": torch.ones(
                (1, mask_len), dtype=torch.long, device=device
            ),
        }
        if "position_ids" in inspect.signature(self.model.forward).parameters:
            kwargs["position_ids"] = torch.arange(
                position_start, total, dtype=torch.long, device=device
            ).unsqueeze(0)
        if "cache_position" in inspect.signature(self.model.forward).parameters:
            kwargs["cache_position"] = torch.arange(
                position_start, total, dtype=torch.long, device=device
            )
        with torch.inference_mode():
            outputs = self.model(**kwargs)
        return outputs

    def _generator_for(self, request_id: str) -> Optional[torch.Generator]:
        if (
            self._sampling_cfg is not None
            and self._sampling_cfg.seed is not None
            and request_id not in self._generators
        ):
            self._generators[request_id] = make_generator(
                self._sampling_cfg.seed, self._input_device
            )
            if self._generators[request_id] is None:
                torch.manual_seed(int(self._sampling_cfg.seed))
        return self._generators.get(request_id)

    # ------------------------------------------------------------------ 前缀缓存

    def _longest_prefix_cache(self, ids: List[int]) -> Optional[Any]:
        best: Optional[tuple] = None
        for key, past in self._prefix_cache.items():
            k = len(key)
            if k == 0 or k > len(ids) or k >= len(ids) + 0:
                continue
            if list(key) == ids[:k] and (best is None or k > len(best[0])):
                best = (key, past)
        if best is None:
            return None
        try:
            return (best[0], copy.deepcopy(best[1]))
        except Exception:  # pragma: no cover - 深拷贝失败则放弃复用
            return None

    def _remember_prefix(self, ctx: List[int], past) -> None:
        try:
            key = tuple(int(t) for t in ctx)
            cloned = copy.deepcopy(past)
        except Exception:  # pragma: no cover
            return
        if key in self._prefix_cache:
            return
        self._prefix_cache[key] = cloned
        self._prefix_order.append(key)
        while len(self._prefix_order) > _MAX_PREFIX_CACHE_ENTRIES:
            old = self._prefix_order.pop(0)
            self._prefix_cache.pop(old, None)

    # ------------------------------------------------------------------ 提交

    async def submit(
        self,
        prompt_token_ids: List[int],
        sampling: AdapterSampling,
        request_id: str,
    ) -> RequestHandle:
        if self.model is None:
            raise EngineError("本地引擎尚未启动")
        if int(sampling.logprobs) < 1:
            raise EngineError("logprobs（probe.probe_k）必须 >= 1")
        request = _LocalRequest(self, prompt_token_ids, sampling, request_id)
        self._requests[request_id] = request
        task = asyncio.get_running_loop().create_task(request._run())
        self._tasks[request_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(request_id, None))
        return request

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        self._tasks.clear()
        self._requests.clear()
        self._prefix_cache.clear()
        self._prefix_order.clear()
        self._generators.clear()
        if self.model is not None:
            del self.model
            self.model = None

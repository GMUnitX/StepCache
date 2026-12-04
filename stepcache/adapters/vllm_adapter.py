"""vLLM 异步引擎适配器（跨版本，公开 API only）。

版本兼容面（基于对 vLLM v0.4.0–v0.34.0 逐版本源码的核对）：

* 引擎获取：``AsyncLLM.from_engine_args(args)``（V1，0.6.4+）或
  ``AsyncLLMEngine.from_engine_args(args)``（V0 ≤0.10.2；0.8.0–0.10.2
  该入口默认已委托给 V1）。两者对适配器透明——本适配器只使用
  ``generate()``（异步生成器）/ ``abort()``（协程）/ ``shutdown()``（同步），
  这三个方法从 0.4.0/0.6.4 到 0.34.0 形状兼容。
* 提示形态：``{"prompt_token_ids": [...]}``（TokensPrompt，0.5.1+）；
  0.4.x 回退到 ``prompt_token_ids=`` 关键字参数。
* 输出形态：``RequestOutputKind.CUMULATIVE`` 是所有版本的默认值
  （``outputs[0].token_ids`` 累积、``logprobs`` 与之对齐）；适配器按
  累积/增量两种形态做归一化，与用户显式设置的 output_kind 无关。
* logprobs：``SamplingParams.logprobs=K`` 全版本可用；``Logprob`` 结构
  （.logprob/.rank/.decoded_token）不变。``EngineArgs.max_logprobs``
  默认 20（0.5.0 起，0.4.0–0.4.3 为 5），适配器自动设置为
  ``max(20, probe_k)``（用户显式覆盖则尊重用户值）。
* 前缀缓存：显式传 ``enable_prefix_caching=True``（V1 默认已开，V0-era
  需要显式开；用户在 engine.kwargs 里可以覆盖）。

适配器不触碰引擎内部：不改调度器、不改 KV cache、不打补丁。
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import inspect
import logging
from typing import Any, Dict, List, Optional

from ..config import EngineConfig
from ..errors import EngineError, EngineNotSupportedError
from .base import AdapterChunk, AdapterSampling, EngineAdapter, RequestHandle

LOGGER = logging.getLogger("stepcache")


def _vllm_version() -> Optional[str]:
    try:
        return importlib.metadata.version("vllm")
    except Exception:
        return None


def _import_async_engine():
    """返回 (engine_cls, engine_family)，family 为 'v1' / 'v0'。

    优先 V1（0.6.4+，0.8.0 起为默认引擎）；V0 入口在所有版本都存在
    （0.11.0 起是 V1 的别名），作为回退。
    """
    errors: list[str] = []
    try:
        from vllm.v1.engine.async_llm import AsyncLLM  # type: ignore

        return AsyncLLM, "v1"
    except Exception as exc:  # pragma: no cover - 取决于安装
        errors.append(f"vllm.v1.engine.async_llm.AsyncLLM: {exc}")
    try:
        from vllm import AsyncLLMEngine  # type: ignore

        return AsyncLLMEngine, "v0"
    except Exception as exc:  # pragma: no cover
        errors.append(f"vllm.AsyncLLMEngine: {exc}")
    raise EngineNotSupportedError(
        "当前安装的 vLLM 不提供任何已适配的异步引擎入口。已尝试:\n  "
        + "\n  ".join(errors)
        + "\nStepCache 的 vLLM 适配层基于公开 API（generate/abort/shutdown），"
        "支持 vLLM 0.6.4+ 的 V1 引擎与 0.4.0–0.10.2 的 V0 入口；"
        "请升级 vLLM 或使用 engine.kind='local'。"
    )


class _VLLMRequestHandle(RequestHandle):
    """一个 vLLM 请求的流式句柄（泵任务 + 队列）。"""

    def __init__(
        self,
        adapter: "VLLMAdapter",
        request_id: str,
        logprobs_k: int,
    ) -> None:
        self.adapter = adapter
        self._request_id = request_id
        self._k = logprobs_k
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = False
        self._acc_ids: List[int] = []
        self._pump_task: Optional[asyncio.Task] = None
        self._aborted = False

    @property
    def request_id(self) -> str:
        return self._request_id

    def start_pump(self, agen) -> None:
        async def _pump() -> None:
            try:
                async for output in agen:
                    chunk = self._normalize_output(output)
                    if chunk is not None:
                        await self._queue.put(chunk)
                    if chunk is not None and chunk.finish_reason is not None:
                        return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.error("vLLM 请求 %s 失败: %s", self._request_id, exc)
                await self._queue.put(("error", exc))
            finally:
                await self._queue.put(None)

        self._pump_task = asyncio.get_running_loop().create_task(_pump())

    def _normalize_output(self, output: Any) -> Optional[AdapterChunk]:
        """把 RequestOutput（累积或增量形态）归一化为增量 chunk。"""
        outputs = getattr(output, "outputs", None)
        if not outputs:
            return None
        completion = outputs[0]
        out_ids = [int(t) for t in (getattr(completion, "token_ids", None) or [])]
        out_lps = getattr(completion, "logprobs", None) or []
        finish_reason = getattr(completion, "finish_reason", None)
        if getattr(output, "finished", False) and not finish_reason:
            finish_reason = "stop"

        acc = self._acc_ids
        cumulative = False
        if len(out_ids) >= len(acc) and (not acc or out_ids[: len(acc)] == acc):
            cumulative = True
        if cumulative:
            new_ids = out_ids[len(acc):]
            new_lps = out_lps[-len(new_ids):] if new_ids else []
            self._acc_ids = out_ids
        else:
            # DELTA 形态（或无法识别）：按增量处理。
            new_ids = out_ids
            new_lps = out_lps
            acc.extend(out_ids)
        if len(new_lps) != len(new_ids):
            # 防御：长度不一致时按可用数量对齐（缺失处补 None）。
            new_lps = list(new_lps) + [None] * max(0, len(new_ids) - len(new_lps))
            new_lps = new_lps[: len(new_ids)]
        reuse = int(getattr(output, "num_cached_tokens", 0) or 0)
        return AdapterChunk(
            token_ids=new_ids,
            logprobs=list(new_lps),
            finish_reason=finish_reason,
            prefix_cache_reuse_tokens=reuse,
        )

    async def next_chunk(self) -> Optional[AdapterChunk]:
        if self._closed:
            return None
        item = await self._queue.get()
        if item is None:
            self._closed = True
            return None
        if isinstance(item, tuple) and item and item[0] == "error":
            self._closed = True
            raise EngineError(f"vLLM 请求失败: {item[1]}") from item[1]
        chunk: AdapterChunk = item
        if chunk.finish_reason is not None:
            self._closed = True
        return chunk

    async def abort(self) -> None:
        """中止请求并保证泵任务退出（幂等）。

        vLLM 各版本的中止行为不同（0.10.1+ 会投递 finish_reason=abort 的
        最终输出；0.7.x–0.9.2 的生成器在 abort 后不会自然终止，必须由调用
        方取消；V0 直接关闭流）。这里先给引擎一个短暂的自然收尾窗口，超时
        则取消泵任务，并解除消费者的阻塞。
        """
        if self._closed or self._aborted:
            return
        self._aborted = True
        try:
            await self.adapter._abort_request(self._request_id)
        except Exception as exc:
            LOGGER.debug("abort(%s) 调用失败（忽略）: %s", self._request_id, exc)
        task = self._pump_task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            except Exception:  # pragma: no cover
                pass
            task = self._pump_task
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._pump_task = None
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except Exception:  # pragma: no cover
            pass

    async def drain(self) -> None:
        """等待泵任务退出（引擎关闭时调用）。"""
        task = self._pump_task
        self._pump_task = None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except Exception:  # pragma: no cover
                task.cancel()


class VLLMAdapter(EngineAdapter):
    """vLLM 异步引擎适配器。"""

    def __init__(self, engine_cfg: EngineConfig, *, probe_k: int = 20) -> None:
        self.cfg = engine_cfg
        self.probe_k = int(probe_k)
        self._engine: Any = None
        self._family: str = "v1"
        self._engine_version: Optional[str] = _vllm_version()
        self._tokenizer_holder = None
        self._max_model_len: Optional[int] = engine_cfg.max_model_len
        self._model_id: str = engine_cfg.model
        self._handles: Dict[str, _VLLMRequestHandle] = {}
        self._closed = False

    # ------------------------------------------------------------------ 生命周期

    async def start(self) -> None:
        if self._engine is not None:
            return
        cfg = self.cfg
        if not cfg.model:
            raise EngineError("vLLM 引擎需要 engine.model（模型名或本地目录）")
        engine_cls, family = _import_async_engine()
        self._family = family
        args = self._build_engine_args(engine_cls)
        # 构造在事件循环线程上进行：V1 的输出处理器会在首次 generate()
        # 时惰性启动；V0 的后台循环也是首次 add_request 时惰性启动。
        # 模型加载会短暂阻塞循环，仅发生在 start() 阶段。
        engine = engine_cls.from_engine_args(args)
        self._engine = engine
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model,
            trust_remote_code=cfg.trust_remote_code,
            use_fast=True,
        )
        if self._max_model_len is None:
            self._max_model_len = self._resolve_max_model_len()
        if not self._model_id:
            self._model_id = cfg.model

    def _build_engine_args(self, engine_cls):
        from vllm.engine.arg_utils import AsyncEngineArgs

        cfg = self.cfg
        kwargs: Dict[str, Any] = dict(cfg.kwargs)
        kwargs.setdefault("model", cfg.model)
        kwargs.setdefault("trust_remote_code", cfg.trust_remote_code)
        kwargs.setdefault("disable_log_stats", True)
        # 前缀缓存：中止+重提的注入路径依赖它；用户可覆盖。
        kwargs.setdefault("enable_prefix_caching", True)
        # logprobs 上限：探针需要 probe_k；用户显式设置则尊重。
        kwargs.setdefault("max_logprobs", max(20, self.probe_k))
        if cfg.max_model_len is not None:
            kwargs.setdefault("max_model_len", int(cfg.max_model_len))
        try:
            args = AsyncEngineArgs(**kwargs)
        except TypeError as exc:
            raise EngineError(
                f"engine.kwargs 含当前 vLLM 版本不支持的参数: {exc}"
            ) from exc
        return args

    def _resolve_max_model_len(self) -> int:
        try:
            cfg = getattr(self._engine, "model_config", None)
            value = getattr(cfg, "max_model_len", None) if cfg else None
            if not value:
                vllm_cfg = getattr(self._engine, "vllm_config", None)
                cache_cfg = getattr(vllm_cfg, "cache_config", None) if vllm_cfg else None
                value = getattr(cache_cfg, "max_model_len", None)
            return int(value) if value else 32768
        except Exception:  # pragma: no cover
            return 32768

    # ------------------------------------------------------------------ 属性

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def tokenizer(self):
        return self._tokenizer_holder

    @tokenizer.setter
    def tokenizer(self, value) -> None:
        self._tokenizer_holder = value

    @property
    def model_device(self) -> str:
        try:
            cfg = getattr(self._engine, "model_config", None)
            device = getattr(cfg, "device", None)
            if device:
                return str(device)
        except Exception:  # pragma: no cover
            pass
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover
            return "cpu"

    @property
    def max_model_len(self) -> int:
        return int(self._max_model_len or 32768)

    @property
    def engine_kind(self) -> str:
        return "vllm"

    @property
    def engine_version(self) -> Optional[str]:
        return self._engine_version

    # ------------------------------------------------------------------ 采样参数

    def _build_sampling_params(self, sampling: AdapterSampling):
        from vllm.sampling_params import SamplingParams

        if int(sampling.no_repeat_ngram_size):
            raise EngineError(
                "no_repeat_ngram_size 依赖逐 token 采样过滤，vLLM 公开 API 不提供"
                "等价能力；请置 0（仅在 engine.kind='local' 下可用）"
            )
        # 禁用语义的字段（top_k / min_p）在版本间的"禁用值"约定不同
        # （0.4.x 用 -1 且拒绝 0；0.9.2+ 用 0），因此禁用时干脆不传，
        # 交给引擎默认值——各版本默认值都是正确的禁用语义。
        kwargs: Dict[str, Any] = {
            "max_tokens": max(1, int(sampling.max_tokens)),
            "temperature": 0.0 if sampling.temperature <= 0 else sampling.temperature,
            "top_p": sampling.top_p,
            "repetition_penalty": sampling.repetition_penalty,
            "logprobs": int(sampling.logprobs),
        }
        if sampling.top_k > 0:
            kwargs["top_k"] = int(sampling.top_k)
        if sampling.min_p > 0.0:
            kwargs["min_p"] = float(sampling.min_p)
        if sampling.seed is not None:
            kwargs["seed"] = int(sampling.seed)
        if sampling.stop:
            kwargs["stop"] = list(sampling.stop)
        if sampling.stop_token_ids:
            kwargs["stop_token_ids"] = [int(t) for t in sampling.stop_token_ids]
        # StepCache 自管解码（保证跨重提的一致增量），关掉引擎侧解码。
        # detokenize 参数自 0.4.2 存在；极旧/极新版本若不接受则回退。
        kwargs["detokenize"] = False
        try:
            return SamplingParams(**kwargs)
        except TypeError:
            kwargs.pop("detokenize", None)
        except Exception as exc:
            raise EngineError(f"构造 SamplingParams 失败: {exc}") from exc
        try:
            return SamplingParams(**kwargs)
        except TypeError as exc:
            raise EngineError(f"构造 SamplingParams 失败: {exc}") from exc

    # ------------------------------------------------------------------ 提交

    async def submit(
        self,
        prompt_token_ids: List[int],
        sampling: AdapterSampling,
        request_id: str,
    ) -> RequestHandle:
        if self._engine is None:
            raise EngineError("vLLM 引擎尚未启动")
        if int(sampling.logprobs) < 1:
            raise EngineError("logprobs（probe.probe_k）必须 >= 1")
        params = self._build_sampling_params(sampling)
        handle = _VLLMRequestHandle(self, request_id, int(sampling.logprobs))
        agen = self._generate_agen(prompt_token_ids, params, request_id)
        handle.start_pump(agen)
        self._handles[request_id] = handle
        return handle

    def _generate_agen(self, prompt_token_ids: List[int], params, request_id: str):
        """按版本选择 generate() 的提示形态。"""
        engine = self._engine
        prompt = {"prompt_token_ids": [int(t) for t in prompt_token_ids]}
        try:
            return engine.generate(
                prompt=prompt, sampling_params=params, request_id=request_id
            )
        except TypeError:
            pass
        # 0.4.x–0.5.0：generate(prompt, sampling_params, request_id,
        # prompt_token_ids=...)。
        return engine.generate(
            None,
            params,
            request_id,
            prompt_token_ids=[int(t) for t in prompt_token_ids],
        )

    async def _abort_request(self, request_id: str) -> None:
        engine = self._engine
        abort = getattr(engine, "abort", None)
        if abort is None:  # pragma: no cover
            LOGGER.warning("引擎没有 abort 方法；无法中止请求 %s", request_id)
            return
        result = abort(request_id)
        if inspect.isawaitable(result):
            await result

    # ------------------------------------------------------------------ 关闭

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in list(self._handles.values()):
            try:
                await handle.abort()
            except Exception:  # pragma: no cover
                pass
        for handle in list(self._handles.values()):
            try:
                await handle.drain()
            except Exception:  # pragma: no cover
                pass
        self._handles.clear()
        engine = self._engine
        if engine is None:
            return
        self._engine = None
        shutdown = getattr(engine, "shutdown", None)
        if callable(shutdown):
            try:
                result = shutdown()
                if inspect.isawaitable(result):
                    await result
                return
            except Exception as exc:
                LOGGER.debug("engine.shutdown() 失败: %s", exc)
        legacy = getattr(engine, "shutdown_background_loop", None)
        if callable(legacy):
            try:
                result = legacy()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:  # pragma: no cover
                LOGGER.debug("shutdown_background_loop() 失败: %s", exc)


async def create_vllm_adapter(
    engine_cfg: EngineConfig, *, probe_k: int = 20
) -> VLLMAdapter:
    adapter = VLLMAdapter(engine_cfg, probe_k=probe_k)
    await adapter.start()
    return adapter

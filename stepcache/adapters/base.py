"""引擎适配器基类。

StepCache 与推理引擎之间只通过这一层薄接口交互：提交请求 → 逐批消费
(token ids + top-K logprobs + finish_reason) → 必要时中止。核心编排
（步骤切分、暂扣、注入、缓存库）完全不知道引擎的存在。

接口是异步的：vLLM 的 AsyncLLM / AsyncLLMEngine 与本地适配器都以
asyncio 生成器形式供数；同步 API 由引擎门面用后台事件循环桥接。

logprobs 约定
-------------
每个生成 token 携带一个 ``dict[token_id -> logprob]``（vLLM ``Logprob``
对象也可，统一由 :func:`stepcache.sketch._logprob_value` 解析），内容是
该 token 被采样时的 top-K 分布（外加被采样的 token 本身）。探针草图由
核心层构造，适配器只搬运原始数据。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AdapterSampling:
    """提交给引擎的采样参数（与 SamplingConfig 字段对应）。"""

    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    seed: Optional[int] = None
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    logprobs: int = 20


@dataclass
class AdapterChunk:
    """一次流式输出批次。

    token_ids 是 **新增** 的 token（适配器负责把累积/增量两种输出形态
    归一化为增量）；logprobs 与 token_ids 对齐，元素可为 None（引擎未返回）。
    finish_reason 非 None 表示请求结束（stop/length/abort/...），该批次
    是最后一批。
    """

    token_ids: List[int] = field(default_factory=list)
    logprobs: List[Optional[Dict[Any, Any]]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    prefix_cache_reuse_tokens: int = 0


class RequestHandle(ABC):
    """一个进行中请求的句柄。"""

    @property
    @abstractmethod
    def request_id(self) -> str:
        ...

    @abstractmethod
    async def next_chunk(self) -> Optional[AdapterChunk]:
        """返回下一批输出；None 表示流已结束（含异常终止后的清理路径）。"""

    @abstractmethod
    async def abort(self) -> None:
        """请求中止（幂等）。中止后 next_chunk() 会尽快返回结束批次。"""


class EngineAdapter(ABC):
    """推理引擎适配器。"""

    @property
    @abstractmethod
    def tokenizer(self):
        """Hugging Face tokenizer（chat template、编码、自管解码都用它）。"""

    @property
    @abstractmethod
    def model_device(self) -> str:
        """模型主设备（如 ``cuda:0`` / ``cpu``），供设备继承。"""

    @property
    @abstractmethod
    def max_model_len(self) -> int:
        """引擎允许的最大上下文 token 数。"""

    @property
    @abstractmethod
    def engine_kind(self) -> str:
        """``vllm`` 或 ``local``。"""

    @property
    @abstractmethod
    def engine_version(self) -> Optional[str]:
        """引擎版本字符串（诊断用，可能为 None）。"""

    @abstractmethod
    async def submit(
        self,
        prompt_token_ids: List[int],
        sampling: AdapterSampling,
        request_id: str,
    ) -> RequestHandle:
        """提交一个请求并返回句柄。prompt 以 token id 给出（跳过模板）。"""

    @abstractmethod
    async def aclose(self) -> None:
        """关闭引擎（幂等）。"""

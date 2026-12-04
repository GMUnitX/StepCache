"""StepCache 配置对象。

所有阈值、缓存策略、设备与采样参数都集中在这里，便于通过 CLI / JSON 复现部署。
配置对象是普通 dataclass：构造时完成类型转换和合法性校验，未知字段一律拒绝
（避免拼写错误被静默忽略）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Optional

_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
_RETRIEVAL_MODES = {"wait", "nonwait"}
_ENGINE_KINDS = {"auto", "vllm", "local"}
_DEVICE_SPECIAL = {"auto", "inherit", ""}


def _build(cls, data):
    """用 dict 构造 dataclass，并拒绝未知字段。"""
    if data is None:
        return cls()
    if isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} 需要 dict 或实例，收到 {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{cls.__name__} 存在未知配置项: {unknown}")
    return cls(**data)


def _as_str_tuple(value, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    items = tuple(str(v) for v in value)
    for item in items:
        if not item:
            raise ValueError(f"{name} 不能包含空字符串")
    # 去重且保序
    return tuple(dict.fromkeys(items))


def _as_int_tuple_values(value, name: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        value = (value,)
    try:
        return tuple(int(v) for v in value)
    except TypeError as exc:  # pragma: no cover
        raise TypeError(f"{name} 必须是整数序列") from exc


@dataclass
class SteppingConfig:
    """步骤切分参数（探针信号 = 相邻 token 的输出分布草图余弦）。

    boundary_threshold:
        相邻两个决策点的输出分布草图余弦相似度 **低于** 该值即切分。
        注意：分布草图的余弦量级与 StepMem 的隐藏状态余弦不同（大致
        偏低且分散），默认值只是起点；不同模型务必用 ``stepcache
        calibrate`` 校准。
    min_step_tokens:
        步骤最短 token 数。未达到该长度时忽略边界信号，避免碎片化。
        默认 1
    max_step_tokens:
        步骤最长 token 数，0 表示不限制。超长时强制切分。
    """

    boundary_threshold: float = 0.50
    min_step_tokens: int = 1
    max_step_tokens: int = 0

    def __post_init__(self) -> None:
        self.boundary_threshold = float(self.boundary_threshold)
        self.min_step_tokens = int(self.min_step_tokens)
        self.max_step_tokens = int(self.max_step_tokens)
        self.validate()

    def validate(self) -> None:
        if not (-1.0 <= self.boundary_threshold <= 1.0):
            raise ValueError("boundary_threshold 必须位于 [-1, 1]")
        if self.min_step_tokens < 1:
            raise ValueError("min_step_tokens 必须 >= 1")
        if self.max_step_tokens < 0:
            raise ValueError("max_step_tokens 必须 >= 0")
        if self.max_step_tokens and self.max_step_tokens < self.min_step_tokens:
            raise ValueError("max_step_tokens 不能小于 min_step_tokens")


@dataclass
class ProbeConfig:
    """输出分布探针参数。

    StepCache 通过 vLLM 公开的 ``logprobs`` 获取每个生成 token 的 top-K
    输出分布，再哈希投影为稠密草图（sketch）作为步骤键与检索键。
    这三个参数决定键空间，**写入缓存后不可再更改**（否则旧键无法匹配，
    需要重建缓存库；CacheStore 加载时会校验并报错）。

    probe_k:
        每个 token 请求的 top-K logprob 数量。必须 <= 引擎侧 max_logprobs
        （vLLM 默认 20，需要更大值时在 engine.kwargs 中传 max_logprobs）。
        越大键的区分度越好，代价是每 token 略多的日志开销。
    sketch_dim:
        哈希投影的稠密维度。默认 1024（float32 下每条约 4KB）。
    sketch_seed:
        splitmix64 哈希种子，跨进程/跨机器必须一致。
    """

    probe_k: int = 20
    sketch_dim: int = 1024
    sketch_seed: int = 0x5E1DCAC4E

    def __post_init__(self) -> None:
        self.probe_k = int(self.probe_k)
        self.sketch_dim = int(self.sketch_dim)
        self.sketch_seed = int(self.sketch_seed)
        self.validate()

    def validate(self) -> None:
        if self.probe_k < 1:
            raise ValueError("probe.probe_k 必须 >= 1")
        if self.sketch_dim < 64:
            raise ValueError("probe.sketch_dim 必须 >= 64")


@dataclass
class RetrievalConfig:
    """检索与缓存注入参数。

    threshold:
        最高余弦相似度大于该值才会注入缓存内容。
    min_score_margin:
        top-1 与 top-2 的相似度差必须 >= 该值，否则视为歧义并放弃召回。
        0 表示关闭，仅使用 top-1 检索。
    max_inject_tokens:
        单次写入回复/上下文的最大 token 数，超出部分截断。
    prefix / suffix:
        缓存文本的可选装饰（会同时出现在回复与上下文中）。默认均为空。
    strip_first_token:
        注入前，若缓存文本以当前步骤首 token 的文本开头，则去掉该前缀，
        避免回复重复首 token。
    exclude_last_written:
        刚写入的上一段步骤几乎必然与当前查询键高度相似，排除以避免
        自激循环（写入模式）。
    exclude_injected:
        默认 False：同一条缓存记录在一次生成中最多注入一次的开关。
    exclude_session:
        是否排除本次生成所属会话写入的步骤（默认 False）。
    retrieve_on_initial_step:
        首个 token 开启首步骤后是否立即检索（两种模式均适用）。
    mode:
        检索发起后的等待策略：
        * ``"wait"``（等待模式）：在步骤首 token 处中止当前请求，
          等检索结果返回后再决定注入或继续。检索期间不生成任何 token。
        * ``"nonwait"``（默认，非等待模式）：不中止请求，继续生成，但至多
          ``max_hold_tokens`` 个 token；这些 token 暂扣不下发。检索结果
          返回时：命中 → 丢弃暂扣 token 并注入缓存内容；未命中 → 释放
          暂扣 token 继续生成。若暂扣满仍未返回，则中止请求并等待
          检索结果。
    max_hold_tokens:
        非等待模式下检索挂起期间最多继续生成的 token 数（默认 1）。
    timeout_seconds:
        检索超时（秒）。超时按未命中处理，避免请求被检索故障无限挂起；
        迟到的命中仍会刷新条目时间戳，但不会注入。

    缓存内容一旦通过阈值与歧义门控，就会同时进入可见回复和上下文
    （通过中止+重提实现），不存在“只进上下文、不出现在回复里”的静默注入。
    """

    enabled: bool = True
    threshold: float = 0.90
    min_score_margin: float = 0.0
    max_inject_tokens: int = 4096
    prefix: str = ""
    suffix: str = ""
    exclude_last_written: bool = False
    exclude_injected: bool = False
    exclude_session: bool = False
    retrieve_on_initial_step: bool = True
    strip_first_token: bool = True
    mode: str = "nonwait"
    max_hold_tokens: int = 1
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.threshold = float(self.threshold)
        self.min_score_margin = float(self.min_score_margin)
        self.max_inject_tokens = int(self.max_inject_tokens)
        self.prefix = str(self.prefix)
        self.suffix = str(self.suffix)
        self.strip_first_token = bool(self.strip_first_token)
        self.mode = str(self.mode).lower()
        self.max_hold_tokens = int(self.max_hold_tokens)
        self.timeout_seconds = float(self.timeout_seconds)
        self.validate()

    def validate(self) -> None:
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("retrieval.threshold 必须位于 [0, 1]")
        if not (0.0 <= self.min_score_margin <= 1.0):
            raise ValueError("retrieval.min_score_margin 必须位于 [0, 1]")
        if self.max_inject_tokens < 1:
            raise ValueError("max_inject_tokens 必须 >= 1")
        if self.mode not in _RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval.mode 必须是 {sorted(_RETRIEVAL_MODES)} 之一，"
                f"收到 {self.mode!r}"
            )
        if self.max_hold_tokens < 1:
            raise ValueError("retrieval.max_hold_tokens 必须 >= 1")
        if self.timeout_seconds <= 0:
            raise ValueError("retrieval.timeout_seconds 必须 > 0")


@dataclass
class CacheConfig:
    """缓存库与缓存文本参数。

    path 为 None 时仅驻留内存；设置路径后支持跨进程持久化。
    capacity:
        缓存库容量上限（条数）。达到上限再写入时，按时间戳从旧到新淘汰
        （被召回过的条目时间戳会被刷新，因此实际语义接近 LRU）。
        默认 100000；内存占用约为
        ``capacity × probe.sketch_dim × 4`` 字节（键矩阵）加文本。
    autosave / save_every:
        自动落盘频率（按写入条数），显式 ``save()`` 总是可用。
    min_tokens_to_store:
        过短步骤不写入；store_final_step 决定生成结束时是否也保存最后
        一个步骤（默认保存；首个步骤两种情况下都不保存）。
    read_only:
        只读模式：只加载/检索/注入，禁止写入、清空、保存与按时间清理
        （内存中的时间戳刷新仍然生效，但不落盘）。
    sanitize_special_tokens:
        移除 tokenizer 注册的特殊 token 字符串；extra_special_tokens
        用于补充自定义特殊字符串。
    dedupe_on_write:
        True 时按缓存文本精确去重（同文本只保留最早条目）。默认 False，
        保持与 StepMem 相同的多键入库行为。
    """

    path: Optional[str] = None
    capacity: int = 100_000
    autosave: bool = True
    save_every: int = 64
    min_tokens_to_store: int = 1
    store_final_step: bool = True
    skip_special_tokens: bool = True
    read_only: bool = False
    sanitize_special_tokens: bool = True
    extra_special_tokens: tuple[str, ...] = ()
    dedupe_on_write: bool = False

    def __post_init__(self) -> None:
        if self.path is not None:
            self.path = str(self.path)
        self.capacity = int(self.capacity)
        self.autosave = bool(self.autosave)
        self.save_every = int(self.save_every)
        self.min_tokens_to_store = int(self.min_tokens_to_store)
        self.store_final_step = bool(self.store_final_step)
        self.skip_special_tokens = bool(self.skip_special_tokens)
        self.read_only = bool(self.read_only)
        self.sanitize_special_tokens = bool(self.sanitize_special_tokens)
        self.extra_special_tokens = _as_str_tuple(
            self.extra_special_tokens, "extra_special_tokens"
        )
        self.dedupe_on_write = bool(self.dedupe_on_write)
        self.validate()

    def validate(self) -> None:
        if self.capacity < 1:
            raise ValueError("cache.capacity 必须 >= 1")
        if self.save_every < 1:
            raise ValueError("cache.save_every 必须 >= 1")
        if self.min_tokens_to_store < 1:
            raise ValueError("cache.min_tokens_to_store 必须 >= 1")


@dataclass
class DevicesConfig:
    """异构设备配置。

    StepCache 的检索（缓存库矩阵运算）与步骤切分（草图构造与余弦）可以
    与主模型分开指定设备：

    * ``"inherit"``（默认）：与推理引擎的模型设备一致（vLLM 通常为 cuda）；
    * ``"cpu"`` / ``"cuda"`` / ``"cuda:0"``：显式指定。

    CPU 上的检索使用 NumPy + BLAS；CUDA 上使用 torch（fp16 键矩阵）。
    步骤切分的单次计算量很小，CPU 通常足够；将检索放到 GPU 可以在
    大容量缓存库下显著降低命中延迟。
    """

    stepping: str = "inherit"
    retrieval: str = "inherit"

    def __post_init__(self) -> None:
        self.stepping = str(self.stepping).strip().lower() or "inherit"
        self.retrieval = str(self.retrieval).strip().lower() or "inherit"
        self.validate()

    def validate(self) -> None:
        for name in ("stepping", "retrieval"):
            value = getattr(self, name)
            if value in _DEVICE_SPECIAL:
                continue
            if value == "cpu" or value.startswith("cuda"):
                continue
            raise ValueError(
                f"devices.{name} 只支持 inherit / auto / cpu / cuda[:index]，"
                f"收到 {value!r}"
            )


@dataclass
class SamplingConfig:
    """采样参数，随每次（重提）请求下发。

    与 StepMem 的字段一致；其中 no_repeat_ngram_size 依赖逐 token 采样
    过滤，vLLM 的公开 API 不提供等价能力，因此非零值仅在 ``local`` 引擎
    下生效，``vllm`` 引擎下会得到明确错误（不会静默忽略）。
    """

    max_new_tokens: int = 4096
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    seed: Optional[int] = None
    stop_strings: tuple[str, ...] = ()
    eos_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.max_new_tokens = int(self.max_new_tokens)
        self.do_sample = bool(self.do_sample)
        self.temperature = float(self.temperature)
        self.top_p = float(self.top_p)
        self.top_k = int(self.top_k)
        self.min_p = float(self.min_p)
        self.repetition_penalty = float(self.repetition_penalty)
        self.no_repeat_ngram_size = int(self.no_repeat_ngram_size)
        if self.seed is not None:
            self.seed = int(self.seed)
        self.stop_strings = _as_str_tuple(self.stop_strings, "stop_strings")
        self.eos_token_ids = _as_int_tuple_values(self.eos_token_ids, "eos_token_ids")
        self.validate()

    def validate(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须 >= 0")
        if self.temperature < 0:
            raise ValueError("temperature 必须 >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p 必须位于 (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k 必须 >= 0")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p 必须位于 [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty 必须 > 0")
        if self.no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")


@dataclass
class EngineConfig:
    """推理引擎配置。

    kind:
        ``"auto"``：可导入 vLLM 时用 vLLM，否则退回本地 torch 引擎；
        ``"vllm"``：强制 vLLM（未安装则报错）；
        ``"local"``：本地 transformers/torch 引擎（离线测试与小规模部署）。
    model:
        模型名或本地目录。
    max_model_len:
        传给引擎的最大上下文长度；None 表示用引擎默认。
    kwargs:
        直接传给引擎构造（vLLM: ``AsyncEngineArgs`` 参数，例如
        ``gpu_memory_utilization``、``max_num_seqs``、``max_logprobs``、
        ``enable_prefix_caching``；local: 额外加载参数）。
    device / dtype / torch_threads:
        仅 ``local`` 引擎使用；vLLM 用自己的 dtype/device 配置。
    """

    kind: str = "auto"
    model: str = ""
    trust_remote_code: bool = False
    max_model_len: Optional[int] = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    device: str = "auto"
    dtype: str = "auto"
    torch_threads: Optional[int] = None

    def __post_init__(self) -> None:
        self.kind = str(self.kind).lower()
        self.model = str(self.model or "")
        self.trust_remote_code = bool(self.trust_remote_code)
        if self.max_model_len is not None:
            self.max_model_len = int(self.max_model_len)
        if not isinstance(self.kwargs, dict):
            raise TypeError("engine.kwargs 必须是 dict")
        self.device = str(self.device)
        self.dtype = str(self.dtype).lower()
        if self.torch_threads is not None:
            self.torch_threads = int(self.torch_threads)
        self.validate()

    def validate(self) -> None:
        if self.kind not in _ENGINE_KINDS:
            raise ValueError(
                f"engine.kind 必须是 {sorted(_ENGINE_KINDS)} 之一，收到 {self.kind!r}"
            )
        if self.dtype not in {"auto", "float32", "float16", "bfloat16", "float64"}:
            raise ValueError(f"engine.dtype 不支持 {self.dtype!r}")
        if self.torch_threads is not None and self.torch_threads < 1:
            raise ValueError("engine.torch_threads 必须 >= 1")
        if self.max_model_len is not None and self.max_model_len < 2:
            raise ValueError("engine.max_model_len 必须 >= 2")


@dataclass
class StepCacheConfig:
    """StepCache 引擎的完整配置。"""

    engine: EngineConfig = field(default_factory=EngineConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    stepping: SteppingConfig = field(default_factory=SteppingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    devices: DevicesConfig = field(default_factory=DevicesConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    system_prompt: Optional[str] = None
    chat_template: Optional[str] = None
    log_level: str = "WARNING"

    def __post_init__(self) -> None:
        self.engine = _build(EngineConfig, self.engine)
        self.probe = _build(ProbeConfig, self.probe)
        self.stepping = _build(SteppingConfig, self.stepping)
        self.retrieval = _build(RetrievalConfig, self.retrieval)
        self.cache = _build(CacheConfig, self.cache)
        self.devices = _build(DevicesConfig, self.devices)
        self.sampling = _build(SamplingConfig, self.sampling)
        if self.system_prompt is not None:
            self.system_prompt = str(self.system_prompt)
        if self.chat_template is not None:
            self.chat_template = str(self.chat_template)
        self.log_level = str(self.log_level).upper()
        self.validate()

    def validate(self) -> None:
        if self.log_level not in _LOG_LEVELS:
            raise ValueError(
                f"log_level 必须是 {sorted(_LOG_LEVELS)} 之一，收到 {self.log_level!r}"
            )
        self.engine.validate()
        self.probe.validate()
        self.stepping.validate()
        self.retrieval.validate()
        self.cache.validate()
        self.devices.validate()
        self.sampling.validate()

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepCacheConfig":
        data = dict(data)
        # 兼容旧键名：cache 子配置在 StepMem 中叫 store
        if "store" in data and "cache" not in data:
            data["cache"] = data.pop("store")
        for key, sub in (
            ("engine", EngineConfig),
            ("probe", ProbeConfig),
            ("stepping", SteppingConfig),
            ("retrieval", RetrievalConfig),
            ("cache", CacheConfig),
            ("devices", DevicesConfig),
            ("sampling", SamplingConfig),
        ):
            if key in data:
                data[key] = _build(sub, data[key])
        return _build(cls, data)

    @classmethod
    def from_json_file(cls, path: str) -> "StepCacheConfig":
        import json

        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_json_file(self, path: str) -> None:
        import json

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

"""StepCache 异常类型。"""

from __future__ import annotations


class StepCacheError(Exception):
    """StepCache 的基础异常。"""


class EngineError(StepCacheError):
    """推理引擎（vLLM / 本地适配器）创建或请求失败。"""


class EngineNotSupportedError(EngineError):
    """当前安装的 vLLM 版本不提供任何已适配的异步引擎 API。

    StepCache 只通过 vLLM 公开 API 集成；未覆盖的版本会得到该明确错误，
    而不是静默失败。错误信息中会列出已尝试的导入路径。
    """


class SketchUnavailableError(StepCacheError):
    """生成 token 没有携带 logprobs（探针信号缺失）。

    默认情况下这不会让请求失败：步骤照常推进，只是不能在该 token 上
    切分/检索。仅当配置要求严格探针时才抛出。
    """


class ContextOverflowError(StepCacheError):
    """上下文长度超过模型可处理的上限。"""


class StoreError(StepCacheError):
    """缓存库读写失败。"""


class DimensionMismatchError(StoreError):
    """查询键/存储键的维度与索引维度不一致。"""


class ConfigMismatchError(StoreError):
    """缓存库的探针参数（sketch_dim / seed / probe_k）与当前配置不一致。"""

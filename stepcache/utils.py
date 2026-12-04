"""通用工具：设备解析、增量解码、特殊 token 净化、确定性哈希、JSON 序列化。

其中增量解码、特殊 token 净化等实现与 StepMem 保持一致（同一作者代码族），
确保两个项目的文本行为可对照。
"""

from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass
from typing import Any, Iterable, Optional, Sequence

import numpy as np

LOGGER = logging.getLogger("stepcache")


# ----------------------------------------------------------------------------
# 设备解析
# ----------------------------------------------------------------------------


def resolve_torch_device(requested: str) -> str:
    """把 ``auto`` / ``inherit`` 以外的设备串规范化为 torch 设备字符串。

    合法输入：``cpu``、``cuda``、``cuda:0`` 等。``auto`` 解析为当前可用
    的最佳设备（cuda > cpu）；``inherit`` 由调用方决定继承对象。
    """
    import torch

    requested = (requested or "auto").strip().lower()
    if requested in ("auto", "inherit"):
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(f"请求设备 {requested!r} 但当前环境没有可用的 CUDA")
        if requested == "cuda" or requested.startswith("cuda:"):
            return requested
        raise ValueError(f"非法 CUDA 设备串: {requested!r}")
    if requested == "cpu":
        return "cpu"
    raise ValueError(
        f"不支持的设备 {requested!r}；支持 inherit / auto / cpu / cuda[:index]"
    )


def device_kind(device: str) -> str:
    """返回设备类型（不含索引），用于选择后端（numpy / torch）。"""
    return (device or "cpu").split(":", 1)[0].lower()


# ----------------------------------------------------------------------------
# token 编解码
# ----------------------------------------------------------------------------


def safe_encode(tokenizer, text: str, add_special_tokens: bool = True) -> list[int]:
    """兼容不同 tokenizer 的 encode 签名，返回 list[int]。"""
    try:
        ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:  # pragma: no cover - 极少数自定义 tokenizer
        ids = tokenizer.encode(text)
    if isinstance(ids, (list, tuple)):
        flat = list(ids)
    else:
        flat = list(ids)
    result: list[int] = []
    for item in flat:
        if isinstance(item, (list, tuple)):
            result.extend(int(i) for i in item)
        else:
            result.append(int(item))
    return result


def safe_decode(tokenizer, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
    """兼容不同 tokenizer 的 decode 签名。"""
    ids = [int(i) for i in ids]
    if not ids:
        return ""
    try:
        return tokenizer.decode(
            ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        try:
            return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        except TypeError:  # pragma: no cover
            return tokenizer.decode(ids)


class IncrementalDecoder:
    """把整段 token 序列的 decode 结果转成增量文本。

    byte-level BPE 在跨 token 的 UTF-8 字符尚未完整时可能先解码出替换字符，
    后续 token 到达后会修正。这里用公共前缀法生成增量，并允许在发生修正时
    重新发送修正后的片段。
    """

    def __init__(self, tokenizer, skip_special_tokens: bool = True) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._ids: list[int] = []
        self._text = ""

    @property
    def text(self) -> str:
        return self._text

    @property
    def ids(self) -> list[int]:
        return list(self._ids)

    def reset(self) -> None:
        self._ids = []
        self._text = ""

    def peek(self, ids: Sequence[int]) -> str:
        return safe_decode(self.tokenizer, ids, self.skip_special_tokens)

    def update(self, ids: Sequence[int]) -> str:
        """更新到给定的完整 token 序列，返回自上次 update 以来的新增文本。"""
        self._ids = [int(i) for i in ids]
        new_text = safe_decode(self.tokenizer, self._ids, self.skip_special_tokens)
        old_text = self._text
        if new_text == old_text:
            return ""
        limit = min(len(old_text), len(new_text))
        common = 0
        while common < limit and old_text[common] == new_text[common]:
            common += 1
        self._text = new_text
        return new_text[common:]


def find_stop_string(
    text: str, stop_strings: Iterable[str]
) -> Optional[tuple[int, str]]:
    """返回最早出现的停止串（位置, 停止串）。"""
    best: Optional[tuple[int, str]] = None
    for stop in stop_strings:
        if not stop:
            continue
        idx = text.find(stop)
        if idx < 0:
            continue
        if best is None or idx < best[0] or (idx == best[0] and len(stop) > len(best[1])):
            best = (idx, stop)
    return best


# ----------------------------------------------------------------------------
# 特殊 token 净化
# ----------------------------------------------------------------------------


def tokenizer_special_strings(tokenizer, extra_tokens: Iterable[str] = ()) -> list[str]:
    """收集需要从缓存文本中剔除的特殊 token 字符串，长串优先。"""
    candidates: set[str] = set()
    for token in extra_tokens or ():
        if isinstance(token, str) and token:
            candidates.add(token)

    values = getattr(tokenizer, "all_special_tokens", None)
    if values:
        try:
            candidates.update(str(t) for t in values if isinstance(t, str) and t)
        except TypeError:  # pragma: no cover - 异常 tokenizer
            pass

    additional = getattr(tokenizer, "additional_special_tokens", None)
    if additional:
        try:
            candidates.update(str(t) for t in additional if isinstance(t, str) and t)
        except TypeError:  # pragma: no cover
            pass

    for attr in (
        "eos_token",
        "bos_token",
        "pad_token",
        "unk_token",
        "sep_token",
        "cls_token",
        "mask_token",
    ):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, str) and value:
            candidates.add(value)
    # 长串先替换，避免短串是长串子串时留下残余。
    return sorted(candidates, key=len, reverse=True)


def sanitize_memory_text(
    text: str,
    tokenizer,
    extra_tokens: Iterable[str] = (),
    *,
    strip: bool = True,
) -> str:
    """移除缓存文本中的特殊 token（EOS/BOS/PAD/UNK/chat 模板标记等）。

    用于：生成步骤写入缓存前；seed 写入前；旧条目注入前。
    """
    if not isinstance(text, str):
        raise TypeError("缓存文本必须是 str")
    if not text:
        return ""
    result = text
    for token in tokenizer_special_strings(tokenizer, extra_tokens):
        if token and token in result:
            result = result.replace(token, "")
    return result.strip() if strip else result


def strip_matched_prefix(memory_text: str, piece: str) -> str:
    """若缓存文本以 piece 开头则去掉该前缀，避免注入与已输出首 token 重复。

    会同时尝试 piece 的首尾空白变体，以及缓存文本自身的前导空白，
    以兼容 BPE 把空格并入 token 的情况。
    """
    if not memory_text or not piece:
        return memory_text
    variants = {
        piece,
        piece.strip(),
        piece.lstrip(),
        piece.rstrip(),
    }
    variants = sorted((v for v in variants if v), key=len, reverse=True)

    for variant in variants:
        if memory_text.startswith(variant):
            return memory_text[len(variant):]

    stripped = memory_text.lstrip()
    if stripped != memory_text:
        for variant in variants:
            if stripped.startswith(variant):
                return stripped[len(variant):]
    return memory_text


# ----------------------------------------------------------------------------
# 模型信息
# ----------------------------------------------------------------------------


def parameter_device(model):
    """模型参数所在设备（兼容 device_map 分片时取第一个参数）。"""
    import torch

    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover
        return torch.device("cpu")


def max_positions_of(model) -> int:
    """从常见配置字段推断最大上下文长度。"""
    config = getattr(model, "config", None)
    for name in (
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
        "seq_length",
    ):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return 2048


def hidden_size_of(model) -> int:
    """从常见配置字段推断隐藏维度（诊断用）。"""
    config = getattr(model, "config", None)
    for name in ("hidden_size", "n_embd", "d_model", "dim"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "embedding_dim"):
        return int(embeddings.embedding_dim)
    raise ValueError("无法从模型配置推断 hidden_size")


# ----------------------------------------------------------------------------
# 确定性哈希（sketch 用，跨进程/跨平台稳定）
# ----------------------------------------------------------------------------

_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _u64(x: int) -> np.uint64:
    return np.uint64(x & 0xFFFFFFFFFFFFFFFF)


def splitmix64(ids: np.ndarray, seed: int) -> np.ndarray:
    """对 token id 数组做 splitmix64 混合，返回 uint64 数组。

    Python 内置 hash() 受 PYTHONHASHSEED 影响不可复现，因此 sketch 必须使用
    自带的无冲突代价可控的确定性哈希；seed 由配置显式给定并持久化，
    改变 seed 会使既有缓存库的键空间失效。
    """
    if ids.dtype != np.uint64:
        ids = ids.astype(np.uint64)
    z = (ids + _u64(int(seed) & 0xFFFFFFFFFFFFFFFF)).astype(np.uint64)
    z = (z + _u64(0x9E3779B97F4A7C15)).astype(np.uint64)
    z = (z ^ (z >> np.uint64(30))) * _u64(0xBF58476D1CE4E5B9)
    z = (z.astype(np.uint64)) & _MASK64
    z = (z ^ (z >> np.uint64(27))) * _u64(0x94D049BB133111EB)
    z = (z.astype(np.uint64)) & _MASK64
    return (z ^ (z >> np.uint64(31))).astype(np.uint64)


# ----------------------------------------------------------------------------
# JSON 序列化
# ----------------------------------------------------------------------------


def to_jsonable(obj: Any) -> Any:
    """递归转换为可 JSON 序列化的结构（numpy/torch/dataclass 均可）。"""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # torch.Tensor 等
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        tensor = obj.detach().cpu()
        return tensor.tolist() if tensor.ndim else tensor.item()
    return str(obj)

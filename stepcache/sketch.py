"""输出分布探针：logprobs → 哈希稠密草图 → 余弦相似度。

StepCache 的探针信号来自 vLLM 公开 API 返回的 top-K logprobs（下一个 token
的输出分布）。单个 token 的探针信号是分布的稠密哈希草图：

1. 取 logprob 字典中相似度最高的 ``probe_k`` 个 (token_id, logprob)；
2. ``exp(logprob)`` 得到相对概率权重（缺尾质量不影响自洽比较）；
3. 每个 (token_id, 权重) 经 splitmix64 确定性哈希投影到 ``sketch_dim`` 维
   （符号随哈希位翻转，近似正交投影），累加成计数向量；
4. L2 归一化——之后所有相似度都是内积，等价余弦。

存储键与查询键走同一管线，键空间自洽；sketch_dim/seed 是键空间的一部分，
由 CacheStore 持久化并在加载时校验。

步骤切分与检索的数学运算可以在 CPU（NumPy）或 CUDA（torch）上执行，
由 ``DevicesConfig`` 控制，默认继承模型设备。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .config import ProbeConfig
from .utils import device_kind, splitmix64

_EPS = 1e-12


class Sketcher:
    """把 logprob 字典转换为稠密归一化草图；按设备选择 NumPy / torch 后端。"""

    def __init__(self, probe: ProbeConfig, device: str = "cpu") -> None:
        probe.validate()
        self.probe = probe
        self.dim = int(probe.sketch_dim)
        self.device = device
        self._kind = device_kind(device)
        if self._kind == "cpu":
            self._torch = None
        else:
            import torch

            self._torch = torch

    # ------------------------------------------------------------------ 构造

    def from_logprobs(self, logprobs: Optional[Mapping[Any, Any]]) -> np.ndarray:
        """从 vLLM 形态的 logprob 字典构造草图（CPU NumPy，float32）。

        字典的键是 token id，值是 ``Logprob`` 对象或浮点数。返回未归一化的
        原始计数向量；空字典/无有效条目返回零向量，由调用方按不可比处理。
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        if not logprobs:
            return vec
        items = []
        for key, value in logprobs.items():
            lp = _logprob_value(value)
            if lp is None or not math.isfinite(lp):
                continue
            try:
                tid = int(key)
            except (TypeError, ValueError):
                continue
            items.append((tid, lp))
        if not items:
            return vec
        # 取 top-K（vLLM 已经给过 top-K，这里排序保证字典顺序无关）。
        items.sort(key=lambda item: item[1], reverse=True)
        items = items[: self.probe.probe_k]
        ids = np.asarray([tid for tid, _ in items], dtype=np.int64)
        weights = np.asarray(
            [math.exp(min(0.0, lp)) for _, lp in items], dtype=np.float64
        )
        h = splitmix64(ids, self.probe.sketch_seed)
        idx = (h % np.uint64(self.dim)).astype(np.int64)
        sign = np.where((h >> np.uint64(63)) & np.uint64(1), np.float32(-1.0), np.float32(1.0))
        np.add.at(vec, idx, (sign * weights.astype(np.float32)))
        return vec

    def normalize(self, vec: np.ndarray) -> np.ndarray:
        """L2 归一化；零向量原样返回（检索/比较时按无效处理）。"""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm < _EPS:
            return arr
        return (arr / norm).astype(np.float32, copy=False)

    def finalize(self, raw: np.ndarray) -> np.ndarray:
        """构造后统一归一化（保留在构造设备上）。"""
        return self.normalize(raw)

    def sketch(self, logprobs: Optional[Mapping[Any, Any]]) -> Optional[np.ndarray]:
        """完整管线：logprob 字典 → 归一化草图。无有效信号时返回 None。"""
        raw = self.from_logprobs(logprobs)
        if not np.any(raw):
            return None
        sketch = self.normalize(raw)
        if self._kind != "cpu":
            # 步骤切分设备与构造设备一致时把草图搬到该设备。
            return self.to_device(sketch)
        return sketch

    def to_device(self, sketch: np.ndarray):
        if self._kind == "cpu":
            return np.asarray(sketch, dtype=np.float32)
        assert self._torch is not None
        return self._torch.as_tensor(sketch, dtype=self._torch.float32, device=self.device)

    # ------------------------------------------------------------------ 相似度

    def cosine(self, a, b) -> Optional[float]:
        """两个草图的余弦相似度；任一为 None/零向量/非有限时返回 None。"""
        if a is None or b is None:
            return None
        if self._kind == "cpu":
            return _cosine_numpy(a, b)
        return _cosine_torch(self._torch, a, b)

    def batch_cosine(self, query, matrix):
        """查询草图与草图矩阵（n×dim，已归一化）的批量内积。"""
        if self._kind == "cpu":
            return np.asarray(matrix, dtype=np.float32) @ np.asarray(query, dtype=np.float32)
        assert self._torch is not None
        with torch_inference(self._torch):
            return (
                self._torch.as_tensor(matrix, device=query.device, dtype=query.dtype) @ query
            )


class torch_inference:
    """torch.inference_mode 的轻量上下文（避免各处重复 import）。"""

    def __init__(self, torch_module) -> None:
        self._cm = torch_module.inference_mode()

    def __enter__(self):
        return self._cm.__enter__()

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def _logprob_value(value: Any) -> Optional[float]:
    """兼容 ``Logprob`` 对象与裸浮点数。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    lp = getattr(value, "logprob", None)
    if isinstance(lp, (int, float)):
        return float(lp)
    return None


def _cosine_numpy(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    av = np.asarray(a, dtype=np.float32).reshape(-1)
    bv = np.asarray(b, dtype=np.float32).reshape(-1)
    if av.shape != bv.shape or av.size == 0:
        return None
    if not (np.all(np.isfinite(av)) and np.all(np.isfinite(bv))):
        return None
    na = float(np.linalg.norm(av))
    nb = float(np.linalg.norm(bv))
    if na < _EPS or nb < _EPS:
        return None
    sim = float(np.dot(av, bv) / (na * nb))
    return max(-1.0, min(1.0, sim))


def _cosine_torch(torch_module, a, b) -> Optional[float]:
    try:
        av = a.detach().to(torch_module.float32).reshape(-1)
        bv = b.detach().to(torch_module.float32).reshape(-1)
    except Exception:  # pragma: no cover - 设备/类型异常按不可比处理
        return None
    if av.numel() != bv.numel() or av.numel() == 0:
        return None
    na = float(torch_module.linalg.vector_norm(av, ord=2).item())
    nb = float(torch_module.linalg.vector_norm(bv, ord=2).item())
    if not math.isfinite(na) or not math.isfinite(nb) or na < _EPS or nb < _EPS:
        return None
    with torch_inference(torch_module):
        sim = float(torch_module.dot(av, bv).item())
    return max(-1.0, min(1.0, sim))


def sketches_invalid(sketches: Sequence[Optional[Any]]) -> bool:
    return all(s is None for s in sketches)

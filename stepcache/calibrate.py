"""阈值校准：用真实生成过程估计草图边界阈值与检索阈值。

步骤边界阈值与检索阈值高度依赖模型和文本分布。输出分布草图的余弦
量级与 StepMem 的隐藏状态余弦不同（softmax 锐化 + top-K 截断 + 哈希
投影都会改变分布形状），因此不要照搬 StepMem 的数值，用本模块按模型
实测：

* 相邻 token 的草图余弦相似度 → 按目标平均步骤长度取分位数；
* 同 prompt / 跨 prompt 的草图成对余弦 → 建议检索阈值取同 prompt p95
  且不低于跨 prompt p99，并报告两个分布的分离度。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .engine import StepCacheAsyncEngine, StepCacheEngine
from .types import ProfileResult


@dataclass
class CalibrationResult:
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.report


def _percentiles(
    values: Sequence[float], points: Sequence[float]
) -> dict[str, Optional[float]]:
    arr = np.asarray(
        [v for v in values if v is not None and np.isfinite(v)], dtype=np.float64
    )
    if arr.size == 0:
        return {f"p{p:g}": None for p in points}
    out = np.percentile(arr, list(points))
    return {f"p{p:g}": float(v) for p, v in zip(points, out)}


def _sketch_matrix(profile: ProfileResult) -> np.ndarray:
    sketches = profile.sketches
    if hasattr(sketches, "detach"):
        sketches = sketches.detach().to("cpu").numpy()
    arr = np.asarray(sketches, dtype=np.float32)
    if arr.ndim != 2:
        return np.empty((0, 0), dtype=np.float32)
    return arr


def _pairwise_cosines(states: np.ndarray) -> list[float]:
    if states.ndim != 2 or states.shape[0] < 2:
        return []
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    states = states[valid]
    norms = norms[valid]
    if states.shape[0] < 2:
        return []
    normalized = states / norms
    matrix = normalized @ normalized.T
    iu, ju = np.triu_indices(matrix.shape[0], k=1)
    return [float(v) for v in matrix[iu, ju]]


def _collect(engine: StepCacheEngine, prompts: Sequence[str], kwargs_per_prompt):
    profiles = []
    for prompt in prompts:
        profiles.append(engine.profile(prompt=prompt, **kwargs_per_prompt))
    return profiles


async def _collect_async(engine: StepCacheAsyncEngine, prompts, kwargs_per_prompt):
    profiles = []
    for prompt in prompts:
        profiles.append(await engine.profile(prompt=prompt, **kwargs_per_prompt))
    return profiles


def calibrate(
    engine: "StepCacheEngine | StepCacheAsyncEngine",
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 64,
    target_step_tokens: int = 8,
    seed: Optional[int] = None,
) -> CalibrationResult:
    """对一组 prompt 做校准，返回可直接打印/序列化的报告。

    同步引擎直接运行；异步引擎会在独立事件循环中完成（也可以在已有
    循环内使用 :func:`calibrate_async`）。
    """
    if isinstance(engine, StepCacheAsyncEngine):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            raise TypeError(
                "在运行中的事件循环里请使用 await calibrate_async(engine, ...)"
            )
        return asyncio.run(
            calibrate_async(
                engine,
                prompts,
                max_new_tokens=max_new_tokens,
                target_step_tokens=target_step_tokens,
                seed=seed,
            )
        )
    # 同步引擎：协程必须在其后台事件循环上执行。
    return engine._run_coro(
        calibrate_async(
            engine._core,
            prompts,
            max_new_tokens=max_new_tokens,
            target_step_tokens=target_step_tokens,
            seed=seed,
        ),
        timeout=None,
    )


async def calibrate_async(
    engine: StepCacheAsyncEngine,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 64,
    target_step_tokens: int = 8,
    seed: Optional[int] = None,
) -> CalibrationResult:
    """异步版校准（可直接在事件循环内 await）。"""
    if not prompts:
        raise ValueError("校准至少需要一个 prompt")
    if target_step_tokens < 1:
        raise ValueError("target_step_tokens 必须 >= 1")
    if max_new_tokens < 2:
        raise ValueError("max_new_tokens 至少为 2 才能得到相邻相似度")

    kwargs_per_prompt = {
        "max_new_tokens": max_new_tokens,
        "sampling": {"do_sample": False, "seed": seed},
    }
    profiles = []
    per_prompt: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts):
        profile = await engine.profile(prompt=prompt, **kwargs_per_prompt)
        profiles.append(profile)
        sims = [s for s in profile.sketch_similarities if s is not None]
        per_prompt.append(
            {
                "index": idx,
                "prompt": prompt,
                "generated_tokens": len(profile.token_ids),
                "finish_reason": profile.finish_reason,
                "sketch_similarity": _percentiles(
                    sims, (5, 10, 12.5, 25, 50, 75, 90, 95)
                ),
                "sketch_pair": _percentiles(
                    _pairwise_cosines(_sketch_matrix(profile)), (50, 90, 95, 99)
                ),
            }
        )

    adjacent_sims = [
        s
        for profile in profiles
        for s in profile.sketch_similarities
        if s is not None
    ]
    within: list[float] = []
    for profile in profiles:
        within.extend(_pairwise_cosines(_sketch_matrix(profile)))
    cross: list[float] = []
    matrices = [_sketch_matrix(profile) for profile in profiles]
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            a, b = matrices[i], matrices[j]
            if a.shape[0] == 0 or b.shape[0] == 0:
                continue
            an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
            bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
            cross.extend((an @ bn.T).reshape(-1).tolist())

    adjacent_p = _percentiles(adjacent_sims, (1, 5, 10, 12.5, 25, 50, 75, 90, 95, 99))
    within_p = _percentiles(within, (5, 25, 50, 75, 90, 95, 99))
    cross_p = _percentiles(cross, (50, 90, 95, 99, 99.9))

    suggested_boundary = None
    if adjacent_sims:
        q = 100.0 / float(target_step_tokens)
        suggested_boundary = float(
            np.clip(np.percentile(adjacent_sims, q), -1.0, 1.0)
        )

    suggested_retrieval = None
    if within:
        within_p95 = float(np.percentile(within, 95))
        cross_floor = float(np.percentile(cross, 99)) if cross else 0.0
        suggested_retrieval = float(
            np.clip(max(within_p95, cross_floor), -1.0, 0.99)
        )

    separation = None
    if within and cross:
        separation = float(
            np.percentile(within, 90) - np.percentile(cross, 99)
        )

    report = {
        "model": engine.model_id,
        "signal": "output-distribution sketch (top-K logprobs, hashed)",
        "prompts": per_prompt,
        "sketch_adjacent_similarity": {
            "count": len(adjacent_sims),
            "percentiles": adjacent_p,
        },
        "sketch_within_prompt": {
            "count": len(within),
            "percentiles": within_p,
        },
        "sketch_cross_prompt": {
            "count": len(cross),
            "percentiles": cross_p,
        },
        "separation_p90_within_minus_p99_cross": separation,
        "target_step_tokens": int(target_step_tokens),
        "suggested_boundary_threshold": suggested_boundary,
        "suggested_retrieval_threshold": suggested_retrieval,
        "notes": [
            "boundary_threshold 取相邻草图相似度的 100/target_step_tokens 分位数，"
            "含义是约每 target_step_tokens 个 token 切一刀。",
            "retrieval_threshold 取同 prompt 草图成对相似度的 p95，并确保不低于"
            "跨 prompt 的 p99；实际使用应结合任务精度需求调整。",
            "草图成对相似度来自所有 token，而不是仅步骤首 token，"
            "因此只是阈值量级参考。",
        ],
    }
    return CalibrationResult(report=report)

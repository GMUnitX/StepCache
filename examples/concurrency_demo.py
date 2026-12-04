"""示例：高并发多用户演示。

多个会话并发请求同一个异步引擎（vLLM 连续批处理不受影响），共享同一个
缓存库；非等待模式 + 容量淘汰同时开启，展示生产形态下的行为。

    python examples/concurrency_demo.py --engine local \
        --model Qwen/Qwen2.5-0.5B-Instruct --concurrency 16
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import time

from stepcache import (
    CacheConfig,
    DevicesConfig,
    EngineConfig,
    RetrievalConfig,
    StepCacheAsyncEngine,
    StepCacheConfig,
    SteppingConfig,
)

_PROMPTS = [
    "用一句话解释什么是熵。",
    "9 的平方是多少？",
    "写一个 Python 反转链表函数。",
    "介绍一下光合作用。",
    "水的化学式是什么？",
]


async def one_request(engine: StepCacheAsyncEngine, idx: int) -> tuple[float, int]:
    prompt = _PROMPTS[idx % len(_PROMPTS)]
    start = time.perf_counter()
    result = await engine.chat(
        [{"role": "user", "content": prompt}],
        sampling={"max_new_tokens": 64},
    )
    elapsed = time.perf_counter() - start
    return elapsed, len(result.injections)


async def main_async(args: argparse.Namespace) -> None:
    cache_path = args.cache or os.path.join(
        tempfile.mkdtemp(prefix="stepcache-demo-"), "cache"
    )
    cfg = StepCacheConfig(
        engine=EngineConfig(
            model=args.model,
            kind=args.engine,
            kwargs={"gpu_memory_utilization": 0.85} if args.engine == "vllm" else {},
        ),
        stepping=SteppingConfig(boundary_threshold=0.50, min_step_tokens=2),
        retrieval=RetrievalConfig(
            enabled=True,
            threshold=args.threshold,
            mode="nonwait",
            max_hold_tokens=1,
            timeout_seconds=8.0,
        ),
        cache=CacheConfig(path=cache_path, capacity=100_000),
        devices=DevicesConfig(),
    )
    async with StepCacheAsyncEngine(cfg) as engine:
        await engine.seed_from_pairs(
            [
                {"prompt": p, "output": f"【缓存示例回答】{p} 的固定回答。"}
                for p in _PROMPTS
            ],
            use_chat_template=True,
        )
        print(f"预热完成：{len(engine.store)} 条")

        start = time.perf_counter()
        pairs = await asyncio.gather(
            *[one_request(engine, i) for i in range(args.concurrency)]
        )
        wall = time.perf_counter() - start
        latencies = [p[0] for p in pairs]
        hits = sum(1 for _, n in pairs if n > 0)
        print(
            f"{args.concurrency} 个并发请求 | 墙钟 {wall:.2f}s | "
            f"延迟 p50={sorted(latencies)[len(latencies)//2]:.2f}s "
            f"max={max(latencies):.2f}s | 注入命中会话数 {hits}"
        )
        stats = await engine.stats()
        print(
            f"缓存库 {stats['count']}/{stats['capacity']} | "
            f"总命中 {stats['total_hits']} | 总召回刷新 {stats['total_recalls']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    )
    parser.add_argument("--engine", default="auto", choices=["auto", "vllm", "local"])
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--cache", default=None)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

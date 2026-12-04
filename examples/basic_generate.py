"""示例：基础生成 + 等待模式检索注入。

先用 examples/seed_and_warmup.py 预热缓存库，再运行：

    python examples/basic_generate.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --prompt "9 的平方是多少？"
"""

from __future__ import annotations

import argparse
import os

from stepcache import (
    CacheConfig,
    EngineConfig,
    RetrievalConfig,
    SamplingConfig,
    StepCacheConfig,
    SteppingConfig,
    StepCacheEngine,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    )
    parser.add_argument("--engine", default="auto", choices=["auto", "vllm", "local"])
    parser.add_argument("--cache", default="./stepcache_store")
    parser.add_argument("--prompt", default="9 的平方是多少？")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--max-inject-tokens", type=int, default=128)
    args = parser.parse_args()

    cfg = StepCacheConfig(
        engine=EngineConfig(model=args.model, kind=args.engine),
        stepping=SteppingConfig(boundary_threshold=0.50, min_step_tokens=2),
        retrieval=RetrievalConfig(
            enabled=True,
            threshold=args.threshold,
            min_score_margin=0.01,
            max_inject_tokens=args.max_inject_tokens,
            mode="wait",
        ),
        cache=CacheConfig(path=args.cache, read_only=False),
        sampling=SamplingConfig(max_new_tokens=64, do_sample=False),
    )

    with StepCacheEngine(cfg) as engine:
        print(f"缓存库: {len(engine.store)} 条 | {args.cache}")
        result = engine.chat(args.prompt)

        print("\n=== 输出 ===")
        print(result.text)
        print("\n=== 缓存决策 ===")
        if not result.injections:
            print("（没有命中缓存；可降低 --threshold 或先运行预热）")
        for item in result.injections:
            print(
                f"- 注入 #{item.record_id} sim={item.similarity:.4f} "
                f"{item.token_count} tokens: {item.text!r}"
            )
        print("\n=== 统计 ===")
        print(result.stats)
        for step in result.steps:
            print(f"步骤 {step.index + 1}: {step.text!r} stored={step.stored}")


if __name__ == "__main__":
    main()

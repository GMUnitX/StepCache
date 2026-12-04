"""示例：预热缓存库（生产关键步骤）。

seed_from_pairs：已知 (prompt → output) 数据对，每条只做一次 1-token 前向
取键，不生成答案——成本最低，适合事实问答类缓存。
warmup：只有 prompt 清单时，写入模式真实生成并按步骤入库。

    python examples/seed_and_warmup.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --pairs seed_pairs.jsonl --prompts-file prompts.txt
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from stepcache import (
    CacheConfig,
    EngineConfig,
    RetrievalConfig,
    SamplingConfig,
    StepCacheConfig,
    SteppingConfig,
    StepCacheEngine,
)

_SAMPLE_PAIRS = [
    {"prompt": "9 的平方是多少？", "output": "9 的平方是 81。"},
    {"prompt": "17 加 25 等于多少？", "output": "17 加 25 等于 42。"},
    {"prompt": "水的化学式是什么？", "output": "水的化学式是 H₂O。"},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    )
    parser.add_argument("--engine", default="auto", choices=["auto", "vllm", "local"])
    parser.add_argument("--cache", default="./stepcache_store")
    parser.add_argument(
        "--pairs", default=None, help="(prompt, output) JSONL 文件；缺省使用内置示例"
    )
    parser.add_argument(
        "--prompts-file", default=None, help="warmup 用 prompt 清单（每行一条）"
    )
    args = parser.parse_args()

    if args.pairs:
        dataset = args.pairs
    else:
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        )
        for record in _SAMPLE_PAIRS:
            tmp.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.close()
        dataset = tmp.name

    cfg = StepCacheConfig(
        engine=EngineConfig(model=args.model, kind=args.engine),
        stepping=SteppingConfig(boundary_threshold=0.50, min_step_tokens=2),
        retrieval=RetrievalConfig(enabled=True, threshold=0.90),
        cache=CacheConfig(path=args.cache, capacity=100_000),
        sampling=SamplingConfig(max_new_tokens=128, do_sample=True, temperature=0.7),
    )

    with StepCacheEngine(cfg) as engine:
        result = engine.seed_from_pairs(dataset, use_chat_template=True)
        print("=== seed 结果 ===")
        print(result.stats.to_dict())
        if result.errors:
            print("错误样例:", result.errors[:3])

        if args.prompts_file:
            prompts = [
                line.strip()
                for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            results = engine.warmup(prompts)
            print(f"=== warmup 完成（{len(results)} 条生成）===")

        engine.save()
        print(f"缓存库: {len(engine.store)} 条 → {args.cache}")


if __name__ == "__main__":
    main()

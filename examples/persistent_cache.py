"""示例：持久化缓存库的维护——统计、按时间清理、显式淘汰、保存。

不加载模型，直接操作缓存目录（适合运维脚本）：

    python examples/persistent_cache.py --cache ./stepcache_store stats
    python examples/persistent_cache.py --cache ./stepcache_store purge --before 2026-12-01T00:00:00
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from stepcache import CacheConfig, CacheStore
from stepcache.errors import StepCacheError


def _parse_before(value: str) -> float:
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc).astimezone()
    return dt.timestamp()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="./stepcache_store")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="查看缓存库统计")
    purge = sub.add_parser("purge", help="删除早于某时间的条目")
    purge.add_argument("--before", required=True)
    evict = sub.add_parser("evict", help="显式淘汰最旧的 N 条")
    evict.add_argument("--count", type=int, default=1)

    args = parser.parse_args()
    path = Path(args.cache)
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"缓存目录不存在: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    store = CacheStore.load(
        str(path),
        dim=int(manifest["dim"]),
        config=CacheConfig(path=str(path), capacity=int(manifest.get("capacity", 100000))),
        probe_meta=manifest.get("probe") or {},
        model_id=manifest.get("model_id"),
    )

    if args.command == "stats":
        info = store.info()
        for key, value in info.items():
            print(f"{key}: {value}")
    elif args.command == "purge":
        cutoff = _parse_before(args.before)
        result = store.purge_before(cutoff)
        print(
            f"已删除 {result.removed} 条（早于 {args.before}），剩余 {result.remaining} 条"
        )
    elif args.command == "evict":
        removed = store.evict_oldest(args.count)
        print(f"已淘汰 {len(removed)} 条: {removed}")
    store.save()


if __name__ == "__main__":
    try:
        main()
    except StepCacheError as exc:
        raise SystemExit(f"缓存库错误: {exc}")

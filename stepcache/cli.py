"""StepCache 命令行：chat / generate / seed / purge / stats / calibrate。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import asdict
from typing import Any, Optional

from .calibrate import calibrate
from .config import StepCacheConfig
from .engine import StepCacheEngine
from .types import (
    DoneEvent,
    InjectionEvent,
    RetrievalEvent,
    TokenEvent,
)

DEFAULT_CACHE = str(Path.home() / ".stepcache" / "cache")


# ----------------------------------------------------------------------------
# 参数解析
# ----------------------------------------------------------------------------


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=os.environ.get("STEPCACHE_MODEL", ""),
        help="模型名或本地目录（也可用环境变量 STEPCACHE_MODEL）",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "vllm", "local"],
        help="推理引擎：auto 优先 vLLM（安装了就用），local 为本地 torch 引擎",
    )
    parser.add_argument("--system", default=None, help="系统提示词（chat）")

    parser.add_argument(
        "--boundary-threshold",
        type=float,
        default=None,
        help="相邻 token 输出分布草图余弦低于该值时切分步骤",
    )
    parser.add_argument("--min-step-tokens", type=int, default=None)
    parser.add_argument("--max-step-tokens", type=int, default=None)

    parser.add_argument("--retrieval-threshold", type=float, default=None)
    parser.add_argument(
        "--retrieval-margin",
        type=float,
        default=None,
        help="top1-top2 相似度差下限；低于该值视为歧义并放弃召回",
    )
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument(
        "--retrieval-mode",
        default=None,
        choices=["wait", "nonwait"],
        help="检索等待策略：wait=等待模式（默认），nonwait=非等待模式",
    )
    parser.add_argument(
        "--max-hold-tokens",
        type=int,
        default=None,
        help="非等待模式下检索挂起期间最多继续生成的 token 数（默认 1）",
    )
    parser.add_argument("--max-inject-tokens", type=int, default=None)
    parser.add_argument("--retrieval-timeout", type=float, default=None)

    parser.add_argument("--cache", default=None, help="缓存目录（设置后跨进程持久化）")
    parser.add_argument("--no-cache", action="store_true", help="强制仅使用内存缓存")
    parser.add_argument(
        "--read-only-cache",
        action="store_true",
        help="只读模式：按步骤边界检索缓存，禁止写入/清空/保存",
    )
    parser.add_argument("--capacity", type=int, default=None, help="缓存库容量上限")
    parser.add_argument(
        "--probe-k", type=int, default=None, help="每个 token 请求的 top-K logprobs"
    )
    parser.add_argument("--sketch-dim", type=int, default=None)
    parser.add_argument(
        "--retrieval-device",
        default=None,
        help="检索设备：inherit（默认，随模型）/ cpu / cuda[:n]",
    )
    parser.add_argument(
        "--stepping-device",
        default=None,
        help="步骤切分设备：inherit（默认）/ cpu / cuda[:n]",
    )
    parser.add_argument("--verbose", action="store_true")


def _add_sampling(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--no-repeat-ngram", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stop", action="append", default=None, help="停止串，可重复")


def _apply_common(cfg: StepCacheConfig, args: argparse.Namespace) -> StepCacheConfig:
    if args.model:
        cfg.engine.model = args.model
    if getattr(args, "engine", None):
        cfg.engine.kind = args.engine
    if getattr(args, "system", None):
        cfg.system_prompt = args.system
    if args.verbose:
        cfg.log_level = "INFO"
    stepping: dict[str, Any] = {}
    if args.boundary_threshold is not None:
        stepping["boundary_threshold"] = args.boundary_threshold
    if args.min_step_tokens is not None:
        stepping["min_step_tokens"] = args.min_step_tokens
    if args.max_step_tokens is not None:
        stepping["max_step_tokens"] = args.max_step_tokens
    if stepping:
        cfg.stepping = {**asdict(cfg.stepping), **stepping}

    retrieval: dict[str, Any] = {}
    if args.retrieval_threshold is not None:
        retrieval["threshold"] = args.retrieval_threshold
    if args.retrieval_margin is not None:
        retrieval["min_score_margin"] = args.retrieval_margin
    if args.no_retrieval:
        retrieval["enabled"] = False
    if args.retrieval_mode is not None:
        retrieval["mode"] = args.retrieval_mode
    if args.max_hold_tokens is not None:
        retrieval["max_hold_tokens"] = args.max_hold_tokens
    if args.max_inject_tokens is not None:
        retrieval["max_inject_tokens"] = args.max_inject_tokens
    if args.retrieval_timeout is not None:
        retrieval["timeout_seconds"] = args.retrieval_timeout
    if retrieval:
        cfg.retrieval = {**asdict(cfg.retrieval), **retrieval}

    cache: dict[str, Any] = {}
    if args.cache:
        cache["path"] = args.cache
    if args.no_cache:
        cache["path"] = None
    if args.read_only_cache:
        cache["read_only"] = True
    if args.capacity is not None:
        cache["capacity"] = args.capacity
    if cache:
        cfg.cache = {**asdict(cfg.cache), **cache}

    probe: dict[str, Any] = {}
    if args.probe_k is not None:
        probe["probe_k"] = args.probe_k
    if args.sketch_dim is not None:
        probe["sketch_dim"] = args.sketch_dim
    if probe:
        cfg.probe = {**asdict(cfg.probe), **probe}

    devices: dict[str, Any] = {}
    if args.retrieval_device:
        devices["retrieval"] = args.retrieval_device
    if args.stepping_device:
        devices["stepping"] = args.stepping_device
    if devices:
        cfg.devices = {**asdict(cfg.devices), **devices}
    return StepCacheConfig.from_dict(cfg.to_dict())


def _apply_sampling(base: dict, args: argparse.Namespace) -> Optional[dict]:
    mapping = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram,
        "seed": args.seed,
    }
    updates = {k: v for k, v in mapping.items() if v is not None}
    if args.stop:
        updates["stop_strings"] = list(args.stop)
    if not updates:
        return None
    merged = dict(base)
    merged.update(updates)
    return merged


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stepcache",
        description="StepCache · 面向 vLLM 的步骤级输出缓存推理引擎",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="交互式多轮对话，支持持久/只读缓存")
    _add_common(chat)
    _add_sampling(chat)
    chat.add_argument("--show-steps", action="store_true", help="显示步骤切分与入库")

    gen = sub.add_parser("generate", help="单次生成")
    _add_common(gen)
    _add_sampling(gen)
    gen.add_argument("--prompt", default="用一句话解释什么是输出缓存。")
    gen.add_argument("--complete", action="store_true", help="按原始文本补全（不套 chat template）")
    gen.add_argument("--show-steps", action="store_true")

    seed = sub.add_parser("seed", help="把 (prompt, output) 数据对写入缓存库（预热）")
    _add_common(seed)
    seed.add_argument("--dataset", required=True, help="JSONL/JSON 文件或 JSON 文本")
    seed.add_argument("--no-chat-template", action="store_true")
    seed.add_argument("--max-samples", type=int, default=None)
    seed.add_argument("--no-dedupe", action="store_true")
    seed.add_argument("--dry-run", action="store_true")
    seed.add_argument("--progress-every", type=int, default=20)

    purge = sub.add_parser("purge", help="删除时间戳早于指定时间的条目（单次清理）")
    _add_common(purge)
    purge.add_argument(
        "--before",
        required=True,
        help="ISO 时间（如 2026-12-01T00:00:00）或 Unix 秒；删除 timestamp 早于它的条目",
    )

    stats = sub.add_parser("stats", help="查看缓存库统计")
    _add_common(stats)

    cal = sub.add_parser("calibrate", help="校准步骤边界/检索阈值")
    _add_common(cal)
    _add_sampling(cal)
    cal.add_argument("--prompt", action="append", required=True, help="校准用 prompt，可重复")
    cal.add_argument("--target-step-tokens", type=int, default=8)
    cal.add_argument("--max-calibration-tokens", type=int, default=64)

    return parser


# ----------------------------------------------------------------------------
# 命令实现
# ----------------------------------------------------------------------------


def _parse_before(value: str) -> float:
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"--before 不是合法时间: {value!r}（ISO 或 Unix 秒）") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc).astimezone()
    return dt.timestamp()


def _print_stats(stats: dict[str, Any]) -> None:
    print("=== 缓存库统计 ===")
    for key in (
        "model_id",
        "engine_kind",
        "engine_version",
        "count",
        "capacity",
        "dim",
        "device",
        "read_only",
        "path",
        "probe",
        "total_adds",
        "total_evictions",
        "total_hits",
        "total_recalls",
        "retrieval_mode",
        "max_hold_tokens",
    ):
        if key in stats:
            print(f"{key}: {stats[key]}")


def cmd_chat(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if not cfg.engine.model:
        cfg.engine.model = os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    if not args.cache and not args.no_cache and cfg.cache.path is None:
        cfg.cache.path = DEFAULT_CACHE
    sampling = _apply_sampling(asdict(cfg.sampling), args)
    history: list[dict[str, str]] = []
    with StepCacheEngine(cfg) as engine:
        print(f"StepCache 就绪 | 引擎={engine.adapter.engine_kind} | 缓存 {len(engine.store)} 条 | 模式={cfg.retrieval.mode}")
        print("命令：/reset /stats /save /purge <ISO时间> /exit")
        while True:
            try:
                user = input("\n用户> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user:
                continue
            if user == "/exit":
                break
            if user == "/reset":
                history.clear()
                print("（对话已清空）")
                continue
            if user == "/stats":
                _print_stats(engine.stats())
                continue
            if user == "/save":
                engine.save()
                print(f"（已保存到 {cfg.cache.path}）")
                continue
            if user.startswith("/purge"):
                parts = user.split(maxsplit=1)
                if len(parts) < 2:
                    print("用法：/purge <ISO时间>")
                    continue
                result = engine.purge_before(_parse_before(parts[1]))
                print(f"（已删除 {result.removed} 条，剩余 {result.remaining} 条）")
                continue

            history.append({"role": "user", "content": user})
            result = None
            for event in engine.stream_chat(history, sampling=sampling):
                if isinstance(event, TokenEvent):
                    print(event.text, end="", flush=True)
                elif isinstance(event, InjectionEvent):
                    print(event.text, end="", flush=True)
                elif isinstance(event, RetrievalEvent) and event.accepted:
                    print(f"\n[注入缓存 #{event.record_id} sim={event.similarity:.3f}]", flush=True)
                elif isinstance(event, DoneEvent):
                    result = event.result
            print()
            if result is not None:
                history.append({"role": "assistant", "content": result.text})
                if args.show_steps:
                    for step in result.steps:
                        print(
                            f"  步骤 {step.index + 1}: {step.text!r} "
                            f"stored={step.stored} retrieval={step.retrieval}"
                        )
                    print(f"  stats={result.stats}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if not cfg.engine.model:
        raise SystemExit("需要 --model 或环境变量 STEPCACHE_MODEL")
    sampling = _apply_sampling(asdict(cfg.sampling), args)
    with StepCacheEngine(cfg) as engine:
        result = None
        iterator = (
            engine.stream_complete(args.prompt, sampling=sampling)
            if args.complete
            else engine.stream_chat(args.prompt, sampling=sampling)
        )
        for event in iterator:
            if isinstance(event, TokenEvent):
                print(event.text, end="", flush=True)
            elif isinstance(event, InjectionEvent):
                print(event.text, end="", flush=True)
            elif isinstance(event, RetrievalEvent) and event.accepted:
                print(
                    f"\n[注入缓存 #{event.record_id} sim={event.similarity:.3f}]",
                    flush=True,
                )
            elif isinstance(event, DoneEvent):
                result = event.result
        print()
        if result is not None:
            print("\n=== 统计 ===")
            print(result.stats)
            if args.show_steps:
                for step in result.steps:
                    print(
                        f"步骤 {step.index + 1}: {step.text!r} stored={step.stored} "
                        f"retrieval={step.retrieval}"
                    )
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if not cfg.engine.model:
        raise SystemExit("需要 --model 或环境变量 STEPCACHE_MODEL")
    if not args.cache and cfg.cache.path is None:
        cfg.cache.path = DEFAULT_CACHE
    with StepCacheEngine(cfg) as engine:
        def progress(done: int, total: int, stored: int) -> None:
            if args.progress_every and (
                done % args.progress_every == 0 or done == total
            ):
                print(f"  进度 {done}/{total}（入库 {stored}）")

        result = engine.seed_from_pairs(
            args.dataset,
            use_chat_template=not args.no_chat_template,
            system_prompt=args.system,
            max_samples=args.max_samples,
            dedupe=not args.no_dedupe,
            dry_run=args.dry_run,
            progress=progress,
        )
        print("=== 预热结果 ===")
        print(result.stats.to_dict())
        if result.errors:
            print(f"错误 {len(result.errors)} 条（前 5 条）:")
            for err in result.errors[:5]:
                print(f"  {err}")
    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if not cfg.cache.path:
        raise SystemExit("需要 --cache 指定缓存目录")
    cutoff = _parse_before(args.before)
    cfg.cache.read_only = False
    cfg.engine.kind = "local"
    cfg.engine.model = cfg.engine.model or "dummy"
    # 不加载模型：直接操作缓存库文件。
    from .store import CacheStore

    manifest_path = Path(cfg.cache.path) / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"缓存目录不存在或没有 manifest.json: {cfg.cache.path}")
    import json as _json

    manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    store = CacheStore.load(
        cfg.cache.path,
        dim=int(manifest["dim"]),
        config=cfg.cache,
        probe_meta=manifest.get("probe") or {},
        model_id=manifest.get("model_id"),
    )
    result = store.purge_before(cutoff)
    print(
        f"已删除 {result.removed} 条（早于 {args.before}），剩余 {result.remaining} 条"
    )
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if cfg.cache.path and not cfg.engine.model:
        # 纯文件统计：不加载模型。
        from .store import CacheStore

        manifest_path = Path(cfg.cache.path) / "manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"缓存目录不存在: {cfg.cache.path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        store = CacheStore.load(
            cfg.cache.path,
            dim=int(manifest["dim"]),
            config=cfg.cache,
            probe_meta=manifest.get("probe") or {},
            model_id=manifest.get("model_id"),
        )
        _print_stats(store.info())
        return 0
    if not cfg.engine.model:
        cfg.engine.model = os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    with StepCacheEngine(cfg) as engine:
        _print_stats(engine.stats())
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = _apply_common(StepCacheConfig(), args)
    if not cfg.engine.model:
        raise SystemExit("需要 --model 或环境变量 STEPCACHE_MODEL")
    cfg.retrieval.enabled = False
    with StepCacheEngine(cfg) as engine:
        result = calibrate(
            engine,
            args.prompt,
            max_new_tokens=args.max_calibration_tokens,
            target_step_tokens=args.target_step_tokens,
            seed=args.seed,
        )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


COMMANDS = {
    "chat": cmd_chat,
    "generate": cmd_generate,
    "seed": cmd_seed,
    "purge": cmd_purge,
    "stats": cmd_stats,
    "calibrate": cmd_calibrate,
}


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = COMMANDS[args.command]
    try:
        return handler(args)
    except KeyboardInterrupt:
        print("\n（已中断）")
        return 130


if __name__ == "__main__":
    sys.exit(main())

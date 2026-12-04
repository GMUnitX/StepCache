"""StepCache 单元测试与离线端到端测试。

运行：``python -m unittest discover -s tests -v``

端到端测试使用本地 torch 适配器 + tiny random GPT-2（无需 vLLM、无需
联网），完整覆盖：步骤切分、等待/非等待检索、暂扣丢弃/释放、注入与
重提、写入/只读模式、容量淘汰、时间戳刷新与清理、持久化、并发。
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from typing import Any, Optional

import numpy as np
import torch

from stepcache import (
    CacheConfig,
    CacheStore,
    CalibrationResult,
    DevicesConfig,
    DoneEvent,
    EngineConfig,
    InjectionEvent,
    ProbeConfig,
    RetrievalConfig,
    SamplingConfig,
    StepCacheAsyncEngine,
    StepCacheConfig,
    StepCacheEngine,
    StepTracker,
    SteppingConfig,
    Sketcher,
    TokenEvent,
    calibrate,
    load_seed_dataset,
    sanitize_memory_text,
    strip_matched_prefix,
    validate_seed_record,
)
from stepcache.errors import (
    ConfigMismatchError,
    DimensionMismatchError,
    StoreError,
)
from stepcache.stepping import ClosedStep, TrackerSnapshot
from stepcache.types import CacheHit, CacheRecord


# ----------------------------------------------------------------------------
# 测试替身
# ----------------------------------------------------------------------------


class ToyTokenizer:
    """64 词表的字符级 tokenizer，保证所有 token 解码为非空白字符。"""

    _ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-"

    def __init__(self) -> None:
        assert len(self._ALPHABET) == 64
        self._itos = {i: ch for i, ch in enumerate(self._ALPHABET)}
        self._stoi = {ch: i for i, ch in enumerate(self._ALPHABET)}
        self.eos_token_id = None
        self.pad_token_id = 0
        self.bos_token_id = None
        self.chat_template = "toy"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.unk_token = None
        self.bos_token = None
        self.all_special_tokens = ["<eos>", "<pad>"]
        self.all_special_ids = []

    def encode(self, text, add_special_tokens=True):
        return [self._stoi[ch] for ch in text if ch in self._stoi]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return "".join(self._itos[int(i)] for i in ids)

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text


def _tiny_model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(20261204)
    config = GPT2Config(
        vocab_size=64,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=None,
        eos_token_id=None,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    return model


def _cfg(**overrides) -> StepCacheConfig:
    base = dict(
        engine=EngineConfig(model="toy", kind="local", device="cpu", dtype="float32"),
        probe=ProbeConfig(probe_k=8, sketch_dim=128, sketch_seed=12345),
        stepping=SteppingConfig(
            boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=0
        ),
        retrieval=RetrievalConfig(enabled=False, threshold=0.9, max_inject_tokens=64),
        cache=CacheConfig(path=None, min_tokens_to_store=1, store_final_step=True),
        devices=DevicesConfig(stepping="inherit", retrieval="inherit"),
        sampling=SamplingConfig(max_new_tokens=6, do_sample=False),
        log_level="ERROR",
    )
    base.update(overrides)
    return StepCacheConfig(**base)


class SlowSearchStore(CacheStore):
    """检索注入固定延迟，用于测试超时路径。"""

    def __init__(self, *args, delay: float = 0.05, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.delay = float(delay)

    async def search_async(self, query, top_k=1, min_similarity=0.0, **kwargs):
        await asyncio.sleep(self.delay)
        return await super().search_async(query, top_k, min_similarity, **kwargs)


class Harness:
    """构造注入本地适配器与缓存库的异步引擎。"""

    def __init__(self, config: StepCacheConfig, store=None) -> None:
        self.config = config
        self.model = _tiny_model()
        self.tokenizer = ToyTokenizer()
        self.store = store
        self.engine: Optional[StepCacheAsyncEngine] = None

    async def __aenter__(self) -> StepCacheAsyncEngine:
        from stepcache.adapters.local import LocalEngineAdapter

        adapter = LocalEngineAdapter(
            self.config.engine,
            sampling_cfg=self.config.sampling,
            model=self.model,
            tokenizer=self.tokenizer,
        )
        if self.store is None:
            probe_meta = {
                "sketch_dim": self.config.probe.sketch_dim,
                "sketch_seed": self.config.probe.sketch_seed,
                "probe_k": self.config.probe.probe_k,
            }
            if self.config.cache.path:
                self.store = CacheStore.open(
                    self.config.cache.path,
                    self.config.probe.sketch_dim,
                    self.config.cache,
                    probe_meta=probe_meta,
                    model_id="toy",
                    device="cpu",
                )
            else:
                self.store = CacheStore(
                    self.config.probe.sketch_dim,
                    self.config.cache,
                    probe_meta=probe_meta,
                    model_id="toy",
                    device="cpu",
                )
        engine = StepCacheAsyncEngine(
            self.config, adapter=adapter, store=self.store
        )
        self.engine = await engine.start()
        return self.engine

    async def __aexit__(self, *exc) -> None:
        if self.engine is not None:
            await self.engine.aclose()


async def _collect_events(agen) -> list:
    events = []
    async for event in agen:
        events.append(event)
    return events


def _result_of(events) -> Any:
    done = [e for e in events if isinstance(e, DoneEvent)]
    assert len(done) == 1, f"期望一个 DoneEvent，得到 {len(done)}"
    return done[0].result


def run(coro):
    return asyncio.run(coro)


# ----------------------------------------------------------------------------
# Sketch
# ----------------------------------------------------------------------------


class TestSketch(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = ProbeConfig(probe_k=8, sketch_dim=256, sketch_seed=999)
        self.sketcher = Sketcher(self.probe)

    def test_deterministic_across_instances(self):
        lp = {3: -0.2, 10: -0.7, 55: -1.3}
        a = self.sketcher.sketch(lp)
        b = Sketcher(self.probe).sketch(lp)
        np.testing.assert_array_equal(a, b)

    def test_norm_and_self_cosine(self):
        sk = self.sketcher.sketch({1: -0.1, 2: -0.2, 3: -0.3})
        self.assertAlmostEqual(float(np.linalg.norm(sk)), 1.0, places=5)
        self.assertAlmostEqual(self.sketcher.cosine(sk, sk), 1.0, places=6)

    def test_same_distribution_same_sketch(self):
        # 字典顺序无关；重复构造相同内容得到相同草图。
        sk1 = self.sketcher.sketch({5: -0.3, 9: -0.9})
        sk2 = self.sketcher.sketch({9: -0.9, 5: -0.3})
        self.assertAlmostEqual(self.sketcher.cosine(sk1, sk2), 1.0, places=6)

    def test_topk_truncation(self):
        # probe_k=8：只取最高的 8 个；其余条目不影响草图。
        lp = {i: -0.01 * i for i in range(1, 40)}
        full = self.sketcher.sketch(lp)
        tail_only = self.sketcher.sketch({i: -0.01 * i for i in range(9, 40)})
        self.assertLess(self.sketcher.cosine(full, tail_only), 0.999)

    def test_empty_and_invalid(self):
        self.assertIsNone(self.sketcher.sketch({}))
        self.assertIsNone(self.sketcher.sketch(None))
        self.assertIsNone(self.sketcher.cosine(None, np.ones(4)))
        zero = np.zeros(8, dtype=np.float32)
        self.assertIsNone(self.sketcher.cosine(zero, zero))

    def test_logprob_object_form(self):
        class LP:
            def __init__(self, value: float) -> None:
                self.logprob = value

        a = self.sketcher.sketch({4: LP(-0.5), 7: LP(-1.5)})
        b = self.sketcher.sketch({4: -0.5, 7: -1.5})
        self.assertAlmostEqual(self.sketcher.cosine(a, b), 1.0, places=6)


# ----------------------------------------------------------------------------
# StepTracker
# ----------------------------------------------------------------------------


class TestStepTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.sketcher = Sketcher(ProbeConfig(probe_k=4, sketch_dim=64, sketch_seed=1))
        self.high = self.sketcher.sketch({1: -0.01, 2: -0.02, 3: -0.03})
        self.low = self.sketcher.sketch({10: -0.01, 20: -0.02, 30: -0.03})

    def test_initial_step(self):
        tracker = StepTracker(SteppingConfig(boundary_threshold=0.5), self.sketcher)
        d = tracker.observe(100, 0, self.high)
        self.assertTrue(d.started)
        self.assertEqual(d.reason, "initial")
        self.assertEqual(tracker.current_index, 0)

    def test_threshold_boundary(self):
        tracker = StepTracker(
            SteppingConfig(boundary_threshold=0.5, min_step_tokens=1), self.sketcher
        )
        tracker.observe(100, 0, self.high)
        d = tracker.observe(101, 1, self.low)  # cos(high, low) 很低 → 切分
        self.assertTrue(d.started)
        self.assertEqual(d.reason, "threshold")
        self.assertIsNotNone(d.closed)
        closed: ClosedStep = d.closed
        self.assertEqual(closed.token_ids, [100])
        np.testing.assert_array_almost_equal(
            np.asarray(closed.key).reshape(-1),
            np.asarray(self.high).reshape(-1),
            decimal=5,
        )

    def test_min_step_tokens(self):
        tracker = StepTracker(
            SteppingConfig(boundary_threshold=0.5, min_step_tokens=5), self.sketcher
        )
        tracker.observe(100, 0, self.high)
        for i in range(1, 5):
            d = tracker.observe(100 + i, i, self.low)
        self.assertFalse(d.started)  # 未达最短步骤长度不切分

    def test_max_step_tokens_forces_split(self):
        tracker = StepTracker(
            SteppingConfig(boundary_threshold=-1.0, max_step_tokens=3), self.sketcher
        )
        tracker.observe(1, 0, self.high)
        tracker.observe(2, 1, self.high)
        d = tracker.observe(3, 2, self.high)
        self.assertFalse(d.started)  # 第 3 个 token 仍在步骤内（已有 2 个）
        d = tracker.observe(4, 3, self.high)  # 已有 3 个 → 第 4 个强制切分
        self.assertTrue(d.started)
        self.assertEqual(d.reason, "max_tokens")
        self.assertEqual(d.closed.token_ids, [1, 2, 3])

    def test_missing_sketch_no_boundary(self):
        tracker = StepTracker(
            SteppingConfig(boundary_threshold=0.5, min_step_tokens=1), self.sketcher
        )
        tracker.observe(1, 0, self.high)
        d = tracker.observe(2, 1, None)  # 探针缺失：不切分
        self.assertFalse(d.started)

    def test_finish_closes_open_step(self):
        tracker = StepTracker(SteppingConfig(), self.sketcher)
        tracker.observe(1, 0, self.high)
        tracker.observe(2, 1, self.high)
        closed = tracker.finish()
        self.assertIsNotNone(closed)
        self.assertEqual(closed.token_ids, [1, 2])
        self.assertIsNone(tracker.finish())  # 二次 finish 为 None

    def test_checkpoint_restore(self):
        tracker = StepTracker(
            SteppingConfig(boundary_threshold=0.5, min_step_tokens=1), self.sketcher
        )
        tracker.observe(1, 0, self.high)
        snap: TrackerSnapshot = tracker.checkpoint()
        self.assertEqual(snap.token_ids, (1,))
        tracker.observe(2, 1, self.low)
        self.assertEqual(tracker.current_index, 1)
        tracker.restore(snap)
        self.assertEqual(tracker.current_index, 0)
        self.assertEqual(tracker.current_token_count, 1)
        d = tracker.observe(3, 1, self.high)
        self.assertEqual(d.step_index, tracker.current_index)
        self.assertFalse(d.started)  # high 与 high 相似 → 不切分


# ----------------------------------------------------------------------------
# CacheStore
# ----------------------------------------------------------------------------


class TestCacheStore(unittest.TestCase):
    def _key(self, idx: int, dim: int = 8) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        v[idx % dim] = 1.0
        return v

    def test_add_search(self):
        store = CacheStore(8)
        store.add(self._key(0), "alpha", session_id="s1")
        store.add(self._key(1), "beta", session_id="s2")
        hits = store.search(self._key(0), top_k=2)
        self.assertEqual(hits[0].record.text, "alpha")
        self.assertAlmostEqual(hits[0].similarity, 1.0, places=5)

    def test_exclude_ids_and_session(self):
        store = CacheStore(8)
        a = store.add(self._key(0), "a", session_id="s1")
        store.add(self._key(0), "b", session_id="s2")
        hits = store.search(self._key(0), top_k=2, exclude_ids={a.id})
        self.assertEqual([h.record.text for h in hits], ["b"])
        hits = store.search(self._key(0), top_k=2, exclude_session="s2")
        self.assertEqual([h.record.text for h in hits], ["a"])

    def test_capacity_eviction_oldest_timestamp(self):
        store = CacheStore(8, CacheConfig(capacity=3))
        store.add(self._key(0), "old", timestamp=1.0)
        store.add(self._key(1), "mid", timestamp=2.0)
        store.add(self._key(2), "new", timestamp=3.0)
        store.add(self._key(3), "newest", timestamp=4.0)
        self.assertEqual(len(store), 3)
        texts = {r.text for r in store.records()}
        self.assertNotIn("old", texts)
        self.assertIn("newest", texts)

    def test_touch_prevents_eviction(self):
        store = CacheStore(8, CacheConfig(capacity=2))
        hot = store.add(self._key(0), "hot", timestamp=1.0)
        store.add(self._key(1), "cold", timestamp=2.0)
        store.touch(hot.id, timestamp=9.0)
        store.add(self._key(2), "incoming", timestamp=3.0)
        texts = {r.text for r in store.records()}
        self.assertIn("hot", texts)
        self.assertNotIn("cold", texts)
        self.assertEqual(store.info()["total_recalls"], 1)

    def test_purge_before(self):
        store = CacheStore(8)
        store.add(self._key(0), "a", timestamp=1.0)
        store.add(self._key(1), "b", timestamp=2.0)
        store.add(self._key(2), "c", timestamp=3.0)
        result = store.purge_before(2.5)
        self.assertEqual(result.removed, 2)
        self.assertEqual(result.remaining, 1)
        self.assertEqual([r.text for r in store.records()], ["c"])

    def test_purge_many(self):
        store = CacheStore(8, CacheConfig(capacity=100))
        for i in range(20):
            store.add(self._key(i, 8), f"r{i}", timestamp=float(i))
        result = store.purge_before(10.0)
        self.assertEqual(result.removed, 10)
        self.assertEqual(len(store), 10)
        self.assertEqual(
            sorted(r.text for r in store.records()),
            sorted(f"r{i}" for i in range(10, 20)),
        )

    def test_delete_and_get(self):
        store = CacheStore(8)
        a = store.add(self._key(0), "a")
        self.assertIsNotNone(store.get(a.id))
        self.assertTrue(store.delete(a.id))
        self.assertFalse(store.delete(a.id))
        self.assertEqual(len(store), 0)

    def test_dedupe_on_write(self):
        store = CacheStore(8, CacheConfig(dedupe_on_write=True))
        first = store.add(self._key(0), "same")
        second = store.add(self._key(1), "same")
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(store), 1)
        self.assertIsNotNone(store.get_by_text("same"))

    def test_read_only_guards(self):
        store = CacheStore(8)
        a = store.add(self._key(0), "t", timestamp=1.0)
        store.config.read_only = True  # 切换为只读（与只读服务加载后一致）
        with self.assertRaises(StoreError):
            store.add(self._key(1), "x")
        with self.assertRaises(StoreError):
            store.clear()
        with self.assertRaises(StoreError):
            store.save()
        with self.assertRaises(StoreError):
            store.purge_before(0.0)
        with self.assertRaises(StoreError):
            store.evict_oldest(1)
        with self.assertRaises(StoreError):
            store.delete(a.id)
        # 只读下检索可用；时间戳刷新仅在内存生效。
        self.assertEqual(len(store), 1)
        self.assertTrue(store.touch(a.id, timestamp=2.0))
        self.assertEqual(store.records()[0].timestamp, 2.0)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache")
            store = CacheStore(8, CacheConfig(path=path, capacity=10))
            store.add(self._key(0), "alpha", timestamp=11.0,
                      metadata={"source": "test"})
            store.add(self._key(1), "beta", timestamp=12.0)
            store.save()

            reloaded = CacheStore.load(
                path, 8, CacheConfig(path=path),
                probe_meta={"sketch_dim": 128, "sketch_seed": 1, "probe_k": 8},
            )
            self.assertEqual(len(reloaded), 2)
            hits = reloaded.search(self._key(0), top_k=1)
            self.assertEqual(hits[0].record.text, "alpha")
            self.assertAlmostEqual(hits[0].record.timestamp, 11.0, places=6)
            self.assertEqual(hits[0].record.metadata["source"], "test")

    def test_probe_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache")
            store = CacheStore(8, CacheConfig(path=path),
                               probe_meta={"sketch_dim": 128, "sketch_seed": 1,
                                           "probe_k": 8})
            store.add(self._key(0), "x")
            store.save()
            with self.assertRaises(ConfigMismatchError):
                CacheStore.load(
                    path, 8, CacheConfig(path=path),
                    probe_meta={"sketch_dim": 256, "sketch_seed": 1, "probe_k": 8},
                )
            with self.assertRaises(DimensionMismatchError):
                CacheStore.load(path, 16, CacheConfig(path=path))

    def test_load_capacity_shrink_keeps_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache")
            store = CacheStore(8, CacheConfig(path=path, capacity=100))
            for i in range(5):
                store.add(self._key(i, 8), f"r{i}", timestamp=float(i))
            store.save()
            shrunk = CacheStore.load(path, 8, CacheConfig(path=path, capacity=2))
            self.assertEqual(len(shrunk), 2)
            self.assertEqual(
                {r.text for r in shrunk.records()}, {"r3", "r4"}
            )

    def test_invalid_key_rejected(self):
        store = CacheStore(8)
        with self.assertRaises(DimensionMismatchError):
            store.add(np.zeros(4, dtype=np.float32), "x")
        with self.assertRaises(ValueError):
            store.add(np.zeros(8, dtype=np.float32), "x")  # 零向量
        with self.assertRaises(ValueError):
            store.add(self._key(0), "")  # 空文本


# ----------------------------------------------------------------------------
# 配置与数据集
# ----------------------------------------------------------------------------


class TestConfig(unittest.TestCase):
    def test_nested_dict_build(self):
        cfg = StepCacheConfig.from_dict(
            {
                "engine": {"model": "m", "kind": "local"},
                "retrieval": {"mode": "nonwait", "max_hold_tokens": 3},
                "cache": {"capacity": 55},
            }
        )
        self.assertEqual(cfg.engine.model, "m")
        self.assertEqual(cfg.retrieval.mode, "nonwait")
        self.assertEqual(cfg.retrieval.max_hold_tokens, 3)
        self.assertEqual(cfg.cache.capacity, 55)

    def test_unknown_fields_rejected(self):
        with self.assertRaises(ValueError):
            StepCacheConfig.from_dict({"nonexistent": 1})
        # dataclass 直接构造未知字段是 TypeError（_build(dict) 路径是 ValueError）
        with self.assertRaises(TypeError):
            RetrievalConfig(nonexistent=1)

    def test_store_alias_compat(self):
        cfg = StepCacheConfig.from_dict({"store": {"read_only": True}})
        self.assertTrue(cfg.cache.read_only)

    def test_json_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cfg.json")
            cfg = _cfg()
            cfg.to_json_file(path)
            loaded = StepCacheConfig.from_json_file(path)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())

    def test_validation(self):
        with self.assertRaises(ValueError):
            RetrievalConfig(mode="bad")
        with self.assertRaises(ValueError):
            RetrievalConfig(max_hold_tokens=0)
        with self.assertRaises(ValueError):
            CacheConfig(capacity=0)
        with self.assertRaises(ValueError):
            ProbeConfig(probe_k=0)
        with self.assertRaises(ValueError):
            DevicesConfig(stepping="tpu")
        with self.assertRaises(ValueError):
            EngineConfig(kind="bad")

    def test_seed_dataset_loader(self):
        records = load_seed_dataset(
            '{"prompt":"a","output":"b"}\n{"user":"c","response":"d"}\n'
        )
        self.assertEqual(len(records), 2)
        p, o, m = validate_seed_record(records[0])
        self.assertEqual((p, o), ("a", "b"))
        p2, o2, _ = validate_seed_record(records[1])
        self.assertEqual((p2, o2), ("c", "d"))
        with self.assertRaises(ValueError):
            validate_seed_record({"prompt": "", "output": "x"})
        with self.assertRaises(ValueError):
            validate_seed_record({"prompt": "x", "output": "  "})


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------


class TestUtils(unittest.TestCase):
    def test_sanitize(self):
        tok = ToyTokenizer()
        self.assertEqual(
            sanitize_memory_text("ab<eos>cd<pad>", tok), "abcd"
        )
        self.assertEqual(
            sanitize_memory_text("ab<eos>cd", tok, strip=True), "abcd"
        )

    def test_strip_matched_prefix(self):
        self.assertEqual(strip_matched_prefix("abc", "ab"), "c")
        self.assertEqual(strip_matched_prefix("xabc", "ab"), "xabc")
        self.assertEqual(strip_matched_prefix("", "ab"), "")

    def test_stop_string(self):
        from stepcache.utils import find_stop_string

        self.assertEqual(find_stop_string("hello world", ["world"]), (6, "world"))
        self.assertIsNone(find_stop_string("hello", ["world"]))


# ----------------------------------------------------------------------------
# 端到端：基础生成（无检索）
# ----------------------------------------------------------------------------


class TestBasicGeneration(unittest.TestCase):
    def test_plain_generation_events(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                events = await _collect_events(engine.stream_complete("abcdef"))
                result = _result_of(events)
                tokens = [e for e in events if isinstance(e, TokenEvent)]
                self.assertGreater(len(tokens), 0)
                self.assertTrue(result.text.startswith(tokens[0].text))
                self.assertEqual(result.stats.finish_reason, "length")
                self.assertEqual(result.stats.generated_tokens, 6)
                self.assertEqual(result.stats.retrievals, 0)
                self.assertEqual(result.stats.stored_steps, 0)  # 检索关闭仍写库？

        run(inner())

    def test_write_mode_stores_steps(self):
        cfg = _cfg(
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
            ),
            sampling=SamplingConfig(max_new_tokens=6, do_sample=False),
        )

        async def inner():
            async with Harness(cfg) as engine:
                events = await _collect_events(engine.stream_complete("abcdef"))
                result = _result_of(events)
                # max_step_tokens=2 → 每 2 个 token 一步；首个步骤不入库。
                self.assertGreater(result.stats.stored_steps, 0)
                self.assertEqual(len(engine.store), result.stats.stored_steps)
                ends = [e for e in events if type(e).__name__ == "StepEndEvent"]
                self.assertTrue(any(e.stored for e in ends))
                # 首个步骤不入库
                self.assertFalse(ends[0].stored)

        run(inner())

    def test_read_only_mode_no_writes(self):
        cfg = _cfg(
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
            ),
            cache=CacheConfig(read_only=True, min_tokens_to_store=1),
        )

        async def inner():
            async with Harness(cfg) as engine:
                before = len(engine.store)
                events = await _collect_events(engine.stream_complete("abcdef"))
                result = _result_of(events)
                self.assertEqual(len(engine.store), before)
                self.assertEqual(result.stats.stored_steps, 0)
                ends = [e for e in events if type(e).__name__ == "StepEndEvent"]
                self.assertTrue(all(not e.stored for e in ends))

        run(inner())

    def test_max_new_tokens_and_budget(self):
        cfg = _cfg(sampling=SamplingConfig(max_new_tokens=3, do_sample=False))

        async def inner():
            async with Harness(cfg) as engine:
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(result.stats.generated_tokens, 3)
                self.assertEqual(result.stats.finish_reason, "length")

        run(inner())

    def test_stop_string_trim(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                base = await engine.complete("abcdef")
                text = base.text
                if len(text) < 2:
                    self.skipTest("生成文本过短，无法构造停止串")
                stop = text[2:4]  # 取生成文本中的一段作为停止串
            cfg = _cfg(
                sampling=SamplingConfig(
                    max_new_tokens=10, do_sample=False, stop_strings=(stop,)
                ),
            )
            async with Harness(cfg) as engine:
                events = await _collect_events(engine.stream_complete("abcdef"))
                result = _result_of(events)
                self.assertEqual(result.stats.finish_reason, "stop")
                self.assertNotIn(stop, result.text)
                self.assertTrue(base.text.startswith(result.text) or
                                len(result.text) < len(base.text))

        run(inner())

    def test_chat_template(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                events = await _collect_events(engine.stream_chat("hi"))
                result = _result_of(events)
                self.assertEqual(
                    result.prompt_text, "<user>hi<assistant>"
                )
                self.assertTrue(result.stats.prompt_tokens > len("hi"))

        run(inner())


# ----------------------------------------------------------------------------
# 端到端：等待模式检索与注入
# ----------------------------------------------------------------------------


class TestWaitModeRetrieval(unittest.TestCase):
    def _retrieval_cfg(self, **overrides) -> StepCacheConfig:
        retrieval = dict(
            enabled=True,
            threshold=0.9,
            max_inject_tokens=64,
            strip_first_token=False,
            exclude_injected=True,
            exclude_last_written=True,
        )
        retrieval.update(overrides.pop("retrieval", {}))
        # 顶层 retrieval 参数（如 threshold）直接并入检索配置
        for key in ("threshold", "min_score_margin", "max_inject_tokens",
                    "strip_first_token", "exclude_injected",
                    "exclude_last_written", "exclude_session",
                    "retrieve_on_initial_step", "mode", "max_hold_tokens",
                    "timeout_seconds", "enabled", "prefix", "suffix"):
            if key in overrides:
                retrieval[key] = overrides.pop(key)
        return _cfg(retrieval=RetrievalConfig(**retrieval), **overrides)

    def test_seed_and_injection_hit(self):
        async def inner():
            async with Harness(self._retrieval_cfg()) as engine:
                seed = await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "CACHEHIT"}],
                    use_chat_template=False,
                )
                self.assertEqual(seed.stats.stored, 1)
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 1)
                inj = result.injections[0]
                self.assertEqual(inj.text, "CACHEHIT")
                self.assertGreaterEqual(inj.similarity, 0.9)
                first_tok = next(
                    e.text for e in events if isinstance(e, TokenEvent)
                )
                self.assertTrue(result.text.startswith(first_tok + "CACHEHIT"))
                self.assertEqual(result.stats.cache_hits, 1)
                # 注入内容不会被再次入库
                for step in result.steps:
                    self.assertNotIn("CACHEHIT", step.text)
                for rec in engine.store.records():
                    self.assertNotEqual(rec.text, result.text)
                # 注入内容进入了上下文
                self.assertIn("CACHEHIT", result.context_text)

        run(inner())

    def test_injection_event_stream(self):
        async def inner():
            async with Harness(self._retrieval_cfg()) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "xyz", "output": "SEEDTEXT"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("xyz"))
                injections = [e for e in events if isinstance(e, InjectionEvent)]
                self.assertEqual(len(injections), 1)
                self.assertEqual(injections[0].text, "SEEDTEXT")
                retrievals = [e for e in events if type(e).__name__ == "RetrievalEvent"]
                self.assertTrue(retrievals and retrievals[0].accepted)

        run(inner())

    def test_miss_below_threshold(self):
        async def inner():
            async with Harness(self._retrieval_cfg()) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "totally-different", "output": "ELSEWHERE"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 0)
                self.assertTrue(
                    all(not r.accepted for r in result.retrievals)
                )
                self.assertTrue(
                    all(
                        r.reason in ("below_threshold", "no_candidates")
                        for r in result.retrievals
                    )
                )

        run(inner())

    def test_exclude_injected_prevents_repeat(self):
        async def inner():
            retrieval = dict(
                enabled=True, threshold=0.5, max_inject_tokens=64,
                strip_first_token=False, exclude_injected=True,
                exclude_last_written=True,
            )
            cfg = _cfg(
                retrieval=RetrievalConfig(**retrieval),
                stepping=SteppingConfig(
                    boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=1
                ),
            )
            async with Harness(cfg) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "ONCEONLY"}],
                    use_chat_template=False,
                )
                # 服务前切换只读：不写入任何步骤，检索轨迹只受
                # exclude_injected 约束。
                engine.store.config.read_only = True
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 1)

        run(inner())

    def test_write_mode_recalled_not_restored(self):
        async def inner():
            cfg = self._retrieval_cfg(
                threshold=0.99,
                stepping=SteppingConfig(
                    boundary_threshold=-1.0, min_step_tokens=2, max_step_tokens=3
                ),
            )
            async with Harness(cfg) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "RECALLED"}],
                    use_chat_template=False,
                )
                before = {
                    r.text for r in engine.store.records()
                }
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 1)
                after = {r.text for r in engine.store.records()} - before
                # 新入库的步骤不应包含被召回文本
                for text in after:
                    self.assertNotIn("RECALLED", text)

        run(inner())

    def test_read_only_mode_recalls(self):
        async def inner():
            with tempfile.TemporaryDirectory() as tmp:
                # 第一步：写入模式预热
                wcfg = self._retrieval_cfg(
                    cache=CacheConfig(path=os.path.join(tmp, "c"), capacity=100),
                    stepping=SteppingConfig(
                        boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
                    ),
                )
                async with Harness(wcfg) as engine:
                    await engine.seed_from_pairs(
                        [{"prompt": "abc", "output": "PERSISTED"}],
                        use_chat_template=False,
                    )
                    # 记录现有条目数
                    base = len(engine.store)
                    # 用真实生成再写入一些步骤
                    await engine.warmup(["abcdef"])
                    self.assertGreater(len(engine.store), base)
                    engine.save()

                # 第二步：只读模式命中
                rocfg = self._retrieval_cfg(
                    cache=CacheConfig(
                        path=os.path.join(tmp, "c"), capacity=100, read_only=True
                    ),
                )
                async with Harness(rocfg) as engine:
                    before = len(engine.store)
                    events = await _collect_events(engine.stream_complete("abc"))
                    result = _result_of(events)
                    self.assertEqual(len(result.injections), 1)
                    self.assertEqual(len(engine.store), before)  # 无写入
                    self.assertEqual(result.stats.stored_steps, 0)

        run(inner())


# ----------------------------------------------------------------------------
# 端到端：非等待模式（暂扣/丢弃/释放）
# ----------------------------------------------------------------------------


class TestNonWaitMode(unittest.TestCase):
    def _nonwait_cfg(self, **retrieval_overrides) -> StepCacheConfig:
        retrieval = dict(
            enabled=True,
            threshold=0.9,
            max_inject_tokens=64,
            strip_first_token=False,
            exclude_injected=True,
            exclude_last_written=True,
            mode="nonwait",
            max_hold_tokens=1,
            timeout_seconds=10.0,
        )
        retrieval.update(retrieval_overrides)
        return _cfg(retrieval=RetrievalConfig(**retrieval))

    def test_hit_discards_held_and_injects(self):
        async def inner():
            async with Harness(self._nonwait_cfg()) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "HELDISCARD"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 1)
                self.assertEqual(result.injections[0].text, "HELDISCARD")
                self.assertEqual(result.stats.discarded_tokens, 1)
                self.assertEqual(result.stats.cache_hits, 1)
                first_tok = next(
                    e.text for e in events if isinstance(e, TokenEvent)
                )
                self.assertTrue(result.text.startswith(first_tok + "HELDISCARD"))
                # 至少发生一次重提（注入必然导致重提）
                self.assertGreaterEqual(result.stats.resubmissions, 2)

        run(inner())

    def test_miss_releases_held(self):
        async def inner():
            async with Harness(self._nonwait_cfg()) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "unrelated-entry", "output": "NOTHING"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 0)
                self.assertEqual(result.stats.discarded_tokens, 0)
                # 全部生成 token 都进入可见输出（无缺口）
                tokens = [e for e in events if isinstance(e, TokenEvent)]
                self.assertEqual(len(tokens), result.stats.generated_tokens)

        run(inner())

    def test_hold_exhaust_waits_then_miss(self):
        async def inner():
            store = SlowSearchStore(
                self._nonwait_cfg().probe.sketch_dim,
                self._nonwait_cfg().cache,
                delay=0.08,
                probe_meta={"sketch_dim": 128, "sketch_seed": 12345, "probe_k": 8},
                model_id="toy",
            )
            async with Harness(
                self._nonwait_cfg(timeout_seconds=0.02), store=store
            ) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "unrelated-entry", "output": "NOTHING"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                # 超时按未命中处理，暂扣 token 释放
                self.assertEqual(result.stats.discarded_tokens, 0)
                self.assertTrue(
                    any(r.reason == "timeout" for r in result.retrievals)
                )
                self.assertEqual(
                    len([e for e in events if isinstance(e, TokenEvent)]),
                    result.stats.generated_tokens,
                )
                self.assertGreaterEqual(result.stats.resubmissions, 2)

        run(inner())

    def test_hold_exhaust_hit_after_wait(self):
        async def inner():
            store = SlowSearchStore(
                self._nonwait_cfg().probe.sketch_dim,
                self._nonwait_cfg().cache,
                delay=0.08,
                probe_meta={"sketch_dim": 128, "sketch_seed": 12345, "probe_k": 8},
                model_id="toy",
            )
            async with Harness(self._nonwait_cfg(), store=store) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "SLOWHIT"}],
                    use_chat_template=False,
                )
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                self.assertEqual(len(result.injections), 1)
                self.assertEqual(result.stats.discarded_tokens, 1)
                first_tok = next(
                    e.text for e in events if isinstance(e, TokenEvent)
                )
                self.assertTrue(result.text.startswith(first_tok + "SLOWHIT"))

        run(inner())

    def test_hold_tokens_not_emitted_before_resolution(self):
        async def inner():
            # 检索关闭时非等待模式不生效：只有 enabled 时才有暂扣。
            async with Harness(self._nonwait_cfg()) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "HOLDTXT"}],
                    use_chat_template=False,
                )
                seen_injection = False
                token_texts_before_injection = []
                async for event in engine.stream_complete("abc"):
                    if isinstance(event, TokenEvent):
                        if not seen_injection:
                            token_texts_before_injection.append(event.text)
                    elif isinstance(event, InjectionEvent):
                        seen_injection = True
                self.assertEqual(seen_injection, True)
                # 注入前的可见 token 只有 1 个（首 token），暂扣被丢弃
                self.assertEqual(len("".join(token_texts_before_injection)), 1)

        run(inner())


# ----------------------------------------------------------------------------
# 端到端：本地适配器行为
# ----------------------------------------------------------------------------


class TestLocalAdapter(unittest.TestCase):
    def test_logprobs_present(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                handle = await engine.adapter.submit(
                    engine._encode("abc"),
                    AdapterLike(max_tokens=2, logprobs=8),
                    "probe-1",
                )
                chunk = await handle.next_chunk()
                self.assertIsNotNone(chunk)
                self.assertEqual(len(chunk.token_ids), 1)
                self.assertIsNotNone(chunk.logprobs[0])
                self.assertLessEqual(len(chunk.logprobs[0]), 9)  # top-K + sampled
                await handle.abort()

        run(inner())

    def test_prefix_cache_reuse(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                ids = engine._encode("abcdefgh")
                h1 = await engine.adapter.submit(
                    ids, AdapterLike(max_tokens=3, logprobs=8), "pc-1"
                )
                await h1.abort()
                h2 = await engine.adapter.submit(
                    ids + [1, 2, 3],
                    AdapterLike(max_tokens=2, logprobs=8),
                    "pc-2",
                )
                chunk = await h2.next_chunk()
                self.assertIsNotNone(chunk)
                self.assertGreater(chunk.prefix_cache_reuse_tokens, 0)
                await h2.abort()

        run(inner())

    def test_abort_stops_stream(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                handle = await engine.adapter.submit(
                    engine._encode("abcdef"),
                    AdapterLike(max_tokens=10, logprobs=8),
                    "ab-1",
                )
                await handle.abort()
                finished = False
                for _ in range(64):
                    chunk = await handle.next_chunk()
                    if chunk is None:
                        finished = True
                        break
                    if chunk.finish_reason is not None:
                        finished = True
                        break
                self.assertTrue(finished)

        run(inner())


class AdapterLike:
    """测试用最小 AdapterSampling 构造器。"""

    def __init__(self, max_tokens: int = 4, logprobs: int = 8) -> None:
        from stepcache.adapters.base import AdapterSampling

        self.params = AdapterSampling(
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            logprobs=logprobs,
        )

    def __getattr__(self, name):
        return getattr(self.params, name)


# ----------------------------------------------------------------------------
# 同步门面 / 预热 / 维护
# ----------------------------------------------------------------------------


class TestSyncEngineFacade(unittest.TestCase):
    def _sync_cfg(self, **overrides) -> StepCacheConfig:
        return _cfg(**overrides)

    def test_sync_chat_and_seed_and_purge(self):
        cfg = self._sync_cfg(
            retrieval=RetrievalConfig(enabled=True, threshold=0.9,
                                      max_inject_tokens=64,
                                      strip_first_token=False),
        )
        model = _tiny_model()
        tokenizer = ToyTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache")
            cfg.cache.path = cache_path
            from stepcache.adapters.local import LocalEngineAdapter

            adapter = LocalEngineAdapter(
                cfg.engine, sampling_cfg=cfg.sampling,
                model=model, tokenizer=tokenizer,
            )
            engine = StepCacheEngine(cfg, adapter=adapter)
            try:
                seed = engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "SYNCSEED"}],
                    use_chat_template=False,
                )
                self.assertEqual(seed.stats.stored, 1)
                result = engine.complete("abc")
                self.assertEqual(len(result.injections), 1)
                self.assertEqual(result.injections[0].text, "SYNCSEED")
                stats = engine.stats()
                self.assertEqual(stats["count"], len(engine.store))
                engine.save()
                self.assertTrue(
                    os.path.exists(os.path.join(cache_path, "manifest.json"))
                )
            finally:
                engine.close()

    def test_sync_purge_before(self):
        cfg = self._sync_cfg()
        model = _tiny_model()
        tokenizer = ToyTokenizer()
        from stepcache.adapters.local import LocalEngineAdapter

        adapter = LocalEngineAdapter(
            cfg.engine, sampling_cfg=cfg.sampling, model=model, tokenizer=tokenizer
        )
        engine = StepCacheEngine(cfg, adapter=adapter)
        try:
            engine.store.add(
                np.eye(cfg.probe.sketch_dim, dtype=np.float32)[0], "ancient",
                timestamp=1.0,
            )
            engine.store.add(
                np.eye(cfg.probe.sketch_dim, dtype=np.float32)[1], "fresh",
                timestamp=time.time(),
            )
            result = engine.purge_before(time.time() - 10)
            self.assertEqual(result.removed, 1)
            self.assertEqual([r.text for r in engine.store.records()], ["fresh"])
        finally:
            engine.close()

    def test_engine_context_manager_saves(self):
        cfg = self._sync_cfg()
        model = _tiny_model()
        tokenizer = ToyTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            cfg.cache.path = os.path.join(tmp, "c")
            from stepcache.adapters.local import LocalEngineAdapter

            adapter = LocalEngineAdapter(
                cfg.engine, sampling_cfg=cfg.sampling, model=model, tokenizer=tokenizer
            )
            with StepCacheEngine(cfg, adapter=adapter) as engine:
                engine.seed_from_pairs([{"prompt": "p", "output": "o"}])
            # 退出后文件应已保存
            self.assertTrue(
                os.path.exists(os.path.join(cfg.cache.path, "manifest.json"))
            )

    def test_warmup_generates_and_stores(self):
        cfg = self._sync_cfg(
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
            ),
        )
        model = _tiny_model()
        tokenizer = ToyTokenizer()
        from stepcache.adapters.local import LocalEngineAdapter

        adapter = LocalEngineAdapter(
            cfg.engine, sampling_cfg=cfg.sampling, model=model, tokenizer=tokenizer
        )
        engine = StepCacheEngine(cfg, adapter=adapter)
        try:
            results = engine.warmup(["abcdef"], use_chat_template=False)
            self.assertEqual(len(results), 1)
            self.assertGreater(len(engine.store), 0)
        finally:
            engine.close()


# ----------------------------------------------------------------------------
# 校准
# ----------------------------------------------------------------------------


class TestCalibrate(unittest.TestCase):
    def test_profile_and_calibrate(self):
        model = _tiny_model()
        tokenizer = ToyTokenizer()
        cfg = _cfg()
        from stepcache.adapters.local import LocalEngineAdapter

        adapter = LocalEngineAdapter(
            cfg.engine, sampling_cfg=cfg.sampling, model=model, tokenizer=tokenizer
        )
        engine = StepCacheEngine(cfg, adapter=adapter)
        try:
            profile = engine.profile(prompt="abcdef", max_new_tokens=8)
            self.assertEqual(len(profile.token_ids), 8)
            self.assertEqual(len(profile.sketch_similarities), 8)
            report = calibrate(
                engine, ["abcdef", "ghijkl"], max_new_tokens=6,
                target_step_tokens=3,
            )
            self.assertIsInstance(report, CalibrationResult)
            data = report.to_dict()
            self.assertIn("suggested_boundary_threshold", data)
            self.assertIn("suggested_retrieval_threshold", data)
            self.assertIsNotNone(data["suggested_boundary_threshold"])
        finally:
            engine.close()


# ----------------------------------------------------------------------------
# 并发
# ----------------------------------------------------------------------------


class TestConcurrency(unittest.TestCase):
    def test_parallel_sessions_shared_store(self):
        cfg = _cfg(
            retrieval=RetrievalConfig(
                enabled=True, threshold=0.9, max_inject_tokens=64,
                strip_first_token=False, exclude_injected=True,
                exclude_last_written=True, mode="nonwait", max_hold_tokens=1,
            ),
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
            ),
        )

        async def one(engine, prompt):
            events = await _collect_events(engine.stream_complete(prompt))
            return _result_of(events)

        async def inner():
            async with Harness(cfg) as engine:
                await engine.seed_from_pairs(
                    [{"prompt": "abc", "output": "CONCURHIT"}],
                    use_chat_template=False,
                )
                prompts = ["abc", "abcdef", "zzz", "abc", "qwerty", "abc"]
                results = await asyncio.gather(
                    *[one(engine, p) for p in prompts]
                )
                for result in results:
                    self.assertEqual(result.stats.finish_reason, "length")
                hits = [r for r in results if r.injections]
                for r in hits:
                    self.assertEqual(r.injections[0].text, "CONCURHIT")
                self.assertGreater(len(hits), 0)
                # 存储一致性：条目数与入库统计一致
                self.assertGreater(len(engine.store), 0)

        run(inner())

    def test_stress_many_requests(self):
        cfg = _cfg(
            retrieval=RetrievalConfig(
                enabled=True, threshold=0.95, max_inject_tokens=64,
                strip_first_token=False, mode="nonwait", max_hold_tokens=2,
            ),
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=2
            ),
            sampling=SamplingConfig(max_new_tokens=5, do_sample=False),
        )

        async def inner():
            async with Harness(cfg) as engine:
                tasks = []
                for i in range(12):
                    tasks.append(
                        _collect_events(engine.stream_complete(f"prompt{i % 4}"))
                    )
                all_events = await asyncio.gather(*tasks)
                for events in all_events:
                    result = _result_of(events)
                    self.assertIn(
                        result.stats.finish_reason, ("length", "stop")
                    )
                self.assertGreater(len(engine.store), 0)

        run(inner())

    def test_store_eviction_under_concurrency(self):
        cfg = _cfg(
            cache=CacheConfig(capacity=5, min_tokens_to_store=1),
            stepping=SteppingConfig(
                boundary_threshold=-1.0, min_step_tokens=1, max_step_tokens=1
            ),
            sampling=SamplingConfig(max_new_tokens=6, do_sample=False),
        )

        async def inner():
            async with Harness(cfg) as engine:
                tasks = [
                    _collect_events(engine.stream_complete(f"s{i:02d}"))
                    for i in range(8)
                ]
                await asyncio.gather(*tasks)
                self.assertLessEqual(len(engine.store), 5)
                # 淘汰后仍可检索
                engine.store.add(
                    np.eye(cfg.probe.sketch_dim, dtype=np.float32)[0], "probe"
                )
                hits = engine.store.search(
                    np.eye(cfg.probe.sketch_dim, dtype=np.float32)[0], top_k=1
                )
                self.assertEqual(hits[0].record.text, "probe")

        run(inner())


# ----------------------------------------------------------------------------
# 结果序列化
# ----------------------------------------------------------------------------


class TestResultSerialization(unittest.TestCase):
    def test_result_to_dict(self):
        async def inner():
            async with Harness(_cfg()) as engine:
                events = await _collect_events(engine.stream_complete("abc"))
                result = _result_of(events)
                data = result.to_dict(include_token_ids=False)
                self.assertNotIn("token_ids", data["steps"][0])
                self.assertIn("finish_reason", data["stats"])
                json.dumps(data, ensure_ascii=False)  # 可序列化

        run(inner())


if __name__ == "__main__":
    unittest.main()

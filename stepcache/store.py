"""输出缓存库：稠密归一化键 + 时间戳淘汰 + 持久化。

实现要点
--------
* 键在写入时做 L2 归一化，检索即内积（等价余弦相似度）。
* CPU 后端使用预分配 NumPy 矩阵（BLAS）；``cuda`` 设备使用 torch 矩阵，
  两者通过 ``device`` 参数切换，行为一致。
* 每条记录带一个 ``timestamp``：写入时创建，被召回（命中注入）时刷新为
  当时；容量达到上限时按时间戳从旧到新淘汰——常用条目因此不会过期。
* ``purge_before(cutoff)`` 单次删除所有时间戳早于 cutoff 的条目。
* 记录采用 JSONL，键采用 .npy，manifest.json 作为提交标记；保存为原子替换。
* 删除使用 swap-remove（末行补位），id 单调递增；键矩阵按需扩容，
  上限为 ``capacity``。
* 所有读写都在 ``threading.RLock`` 内进行，可安全地被异步引擎的
  多个并发请求与检索线程共享。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, List, Optional

import numpy as np

from .config import CacheConfig
from .errors import ConfigMismatchError, DimensionMismatchError, StoreError
from .types import CacheHit, CacheRecord, PurgeResult
from .utils import device_kind

LOGGER = logging.getLogger("stepcache")

_FORMAT = "stepcache-cache-store"
_VERSION = 1
_MIN_ALLOC = 64


def _normalize_key(key, dim: int, *, name: str = "key") -> np.ndarray:
    """接受 numpy / torch 输入，归一化为 CPU float32 一维向量。"""
    if hasattr(key, "detach"):  # torch tensor
        key = key.detach().to("cpu", np.float32).numpy()
    arr = np.asarray(key, dtype=np.float32).reshape(-1)
    if arr.size != dim:
        raise DimensionMismatchError(f"{name} 维度为 {arr.size}，索引维度为 {dim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 包含 NaN/Inf")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"{name} 的 L2 范数为 0，无法用于余弦检索")
    return (arr / norm).astype(np.float32, copy=False)


class CacheStore:
    """输出缓存条目的向量索引（容量受限，按时间戳淘汰）。"""

    def __init__(
        self,
        dim: int,
        config: Optional[CacheConfig] = None,
        *,
        probe_meta: Optional[dict[str, Any]] = None,
        model_id: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        if int(dim) <= 0:
            raise ValueError("dim 必须 > 0")
        self.dim = int(dim)
        self.config = config or CacheConfig()
        self.config.validate()
        self.probe_meta = dict(probe_meta or {})
        self.model_id = model_id
        self._device = device
        self._kind = device_kind(device)
        self._lock = threading.RLock()

        self._records: List[CacheRecord] = []
        self._capacity = int(self.config.capacity)
        self._alloc = max(_MIN_ALLOC, min(self._capacity, 1024))
        self._keys = self._alloc_keys(self._alloc)
        self._ts = np.zeros(self._alloc, dtype=np.float64)
        self._count = 0
        self._next_id = 1
        self._id_to_idx: dict[int, int] = {}
        self._text_to_id: dict[str, int] = {}
        self._created_at = time.time()
        self._updated_at = self._created_at
        self._adds_since_save = 0
        self._autosave_broken = False
        self._total_adds = 0
        self._total_evictions = 0
        self._total_hits = 0
        self._total_recalls = 0

    # ------------------------------------------------------------------ 后端

    def _alloc_keys(self, rows: int):
        if self._kind == "cpu":
            return np.empty((rows, self.dim), dtype=np.float32)
        import torch

        return torch.empty((rows, self.dim), dtype=torch.float32, device=self._device)

    def _row_to_cpu(self, row) -> np.ndarray:
        if self._kind == "cpu":
            return np.asarray(row, dtype=np.float32)
        return row.detach().to("cpu", np.float32).numpy()

    @property
    def device(self) -> str:
        return self._device

    # ------------------------------------------------------------------ 基础信息

    def __len__(self) -> int:
        with self._lock:
            return self._count

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def read_only(self) -> bool:
        """只读模式：允许加载/检索，禁止写入、清空、保存与按时间清理。"""
        return bool(self.config.read_only)

    @property
    def path(self) -> Optional[str]:
        return self.config.path

    @property
    def probe_params(self) -> dict[str, Any]:
        """键空间参数（加载校验用）。"""
        meta = dict(self.probe_meta)
        meta.setdefault("dim", self.dim)
        return meta

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "count": self._count,
                "capacity": self._capacity,
                "dim": self.dim,
                "device": self._device,
                "read_only": self.read_only,
                "path": self.config.path,
                "model_id": self.model_id,
                "probe": dict(self.probe_meta),
                "total_adds": self._total_adds,
                "total_evictions": self._total_evictions,
                "total_hits": self._total_hits,
                "total_recalls": self._total_recalls,
                "created_at": self._created_at,
                "updated_at": self._updated_at,
            }

    def records(self) -> tuple[CacheRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def get(self, record_id: int) -> Optional[CacheRecord]:
        with self._lock:
            idx = self._id_to_idx.get(int(record_id))
            return None if idx is None else self._records[idx]

    def get_by_text(self, text: str) -> Optional[CacheRecord]:
        with self._lock:
            rid = self._text_to_id.get(text)
            return None if rid is None else self._records[self._id_to_idx[rid]]

    # ------------------------------------------------------------------ 写入

    def add(
        self,
        key,
        text: str,
        *,
        session_id: str = "",
        step_index: int = 0,
        token_count: int = 0,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[float] = None,
        autosave: bool = True,
    ) -> CacheRecord:
        """写入一条（存储键，输出文本）缓存条目并返回记录。

        ``autosave=False`` 用于批量预热：避免每 N 条重写整个索引，由调用方
        在批量结束后显式 ``save()``。
        """
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止写入；请设置 cache.read_only=False")
        if not isinstance(text, str) or not text:
            raise ValueError("缓存文本不能为空")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata 必须是 dict")
        try:
            json.dumps(metadata, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("metadata 必须可 JSON 序列化") from exc
        normalized = _normalize_key(key, self.dim)

        with self._lock:
            if self.config.dedupe_on_write and text in self._text_to_id:
                return self._records[self._id_to_idx[self._text_to_id[text]]]
            if self._count >= self._capacity:
                self._evict_oldest_locked(1)

            if self._count == self._alloc:
                self._grow(min(self._capacity, max(self._alloc * 2, _MIN_ALLOC)))
            idx = self._count
            self._write_row(idx, normalized)
            record = CacheRecord(
                id=self._next_id,
                text=text,
                session_id=str(session_id),
                step_index=int(step_index),
                token_count=int(token_count),
                timestamp=float(timestamp if timestamp is not None else time.time()),
                metadata=dict(metadata),
            )
            self._records.append(record)
            self._ts[idx] = record.timestamp
            self._id_to_idx[record.id] = idx
            self._text_to_id[text] = record.id
            self._next_id += 1
            self._count += 1
            self._total_adds += 1
            self._updated_at = record.timestamp
            self._adds_since_save += 1
            if autosave:
                self._maybe_autosave()
            return record

    def _write_row(self, idx: int, normalized: np.ndarray) -> None:
        if self._kind == "cpu":
            self._keys[idx] = normalized
        else:
            import torch

            self._keys[idx] = torch.as_tensor(
                normalized, dtype=torch.float32, device=self._device
            )

    def _grow(self, rows: int) -> None:
        rows = int(rows)
        new_keys = self._alloc_keys(rows)
        if self._count:
            if self._kind == "cpu":
                new_keys[: self._count] = self._keys[: self._count]
            else:
                new_keys[: self._count] = self._keys[: self._count].to(new_keys.device)
        new_ts = np.zeros(rows, dtype=np.float64)
        if self._count:
            new_ts[: self._count] = self._ts[: self._count]
        self._keys = new_keys
        self._ts = new_ts
        self._alloc = rows

    def _maybe_autosave(self) -> None:
        cfg = self.config
        if self.read_only or not cfg.autosave or not cfg.path or self._autosave_broken:
            return
        if self._adds_since_save < cfg.save_every:
            return
        try:
            self.save()
        except Exception as exc:  # 自动保存失败不应中断生成
            self._autosave_broken = True
            LOGGER.error("StepCache 自动保存失败，已暂停自动保存: %s", exc)

    # ------------------------------------------------------------------ 淘汰/清理

    def _evict_oldest_locked(self, n: int) -> list[int]:
        """淘汰时间戳最早的 n 条（不足 n 条时全部淘汰）。返回被淘汰 id。"""
        removed: list[int] = []
        for _ in range(max(0, int(n))):
            if self._count <= 0:
                break
            victim = int(np.argmin(self._ts[: self._count]))
            record = self._records[victim]
            removed.append(record.id)
            self._remove_at_locked(victim)
            self._total_evictions += 1
        return removed

    def _remove_at_locked(self, idx: int) -> CacheRecord:
        """swap-remove：末行补位到 idx。要求 idx < count。"""
        last = self._count - 1
        record = self._records[idx]
        if idx != last:
            moved = self._records[last]
            if self._kind == "cpu":
                self._keys[idx] = self._keys[last]
            else:
                self._keys[idx] = self._keys[last]
            self._ts[idx] = self._ts[last]
            self._records[idx] = moved
            self._id_to_idx[moved.id] = idx
        self._records.pop()
        self._ts[self._count - 1] = 0.0
        self._id_to_idx.pop(record.id, None)
        if self.config.dedupe_on_write:
            self._text_to_id.pop(record.text, None)
        self._count = last
        return record

    def evict_oldest(self, n: int = 1) -> list[int]:
        """显式淘汰时间戳最早的 n 条，返回被淘汰的记录 id。"""
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止淘汰")
        with self._lock:
            return self._evict_oldest_locked(int(n))

    def delete(self, record_id: int) -> bool:
        """按 id 删除单条（不存在返回 False）。"""
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止删除")
        with self._lock:
            idx = self._id_to_idx.get(int(record_id))
            if idx is None:
                return False
            self._remove_at_locked(idx)
            return True

    def purge_before(self, cutoff: float) -> PurgeResult:
        """单次删除所有时间戳早于 ``cutoff`` 的条目，返回清理结果。"""
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止清理")
        cutoff = float(cutoff)
        with self._lock:
            dead = {
                idx
                for idx in range(self._count)
                if self._ts[idx] < cutoff
            }
            removed_ids: list[int] = []
            # 从后往前走，swap-remove 挪动的是已检查过的末行，安全。
            idx = self._count - 1
            while idx >= 0:
                if idx in dead:
                    record = self._records[idx]
                    removed_ids.append(record.id)
                    self._remove_at_locked(idx)
                    self._total_evictions += 1
                idx -= 1
            removed_ids.reverse()  # 恢复按 id 升序
            self._updated_at = time.time()
            self._adds_since_save = 0
            result = PurgeResult(
                removed=len(removed_ids),
                record_ids=removed_ids,
                remaining=self._count,
                cutoff=cutoff,
            )
        if self.config.path and result.removed and self.config.autosave:
            try:
                self.save()
            except Exception as exc:
                LOGGER.error("清理后自动保存失败: %s", exc)
        return result

    def clear(self) -> None:
        """清空内存中的索引（不自动落盘，需显式 ``save()``）。"""
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止清空")
        with self._lock:
            self._records.clear()
            self._id_to_idx.clear()
            self._text_to_id.clear()
            self._alloc = max(_MIN_ALLOC, min(self._capacity, 1024))
            self._keys = self._alloc_keys(self._alloc)
            self._ts = np.zeros(self._alloc, dtype=np.float64)
            self._count = 0
            self._next_id = 1
            self._adds_since_save = 0
            self._autosave_broken = False
            self._updated_at = time.time()

    def touch(self, record_id: int, timestamp: Optional[float] = None) -> bool:
        """召回刷新：把条目的时间戳改为当前时间（默认）或指定时间。

        这是容量淘汰策略的一半：被召回（命中注入）的条目因此不会因
        长期服役而被淘汰。只读模式下仅更新内存中的时间戳，不落盘。
        """
        value = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            idx = self._id_to_idx.get(int(record_id))
            if idx is None:
                return False
            self._ts[idx] = value
            self._records[idx].timestamp = value
            self._total_recalls += 1
            return True

    # ------------------------------------------------------------------ 检索

    def search(
        self,
        query,
        top_k: int = 1,
        min_similarity: float = 0.0,
        *,
        exclude_ids: Optional[Iterable[int]] = None,
        exclude_session: Optional[str] = None,
    ) -> list[CacheHit]:
        """检索 top_k 条缓存，按余弦相似度降序。

        ``min_similarity`` 为包含式下界；严格大于阈值的判定由引擎层执行。
        ``exclude_ids`` / ``exclude_session`` 在排序前生效。
        """
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k 必须 >= 1")
        q = _normalize_key(query, self.dim, name="query")
        excluded_ids = {int(i) for i in exclude_ids} if exclude_ids else set()

        with self._lock:
            n = self._count
            if n == 0:
                return []

            excluded_idx: set[int] = set()
            for rid in excluded_ids:
                idx = self._id_to_idx.get(rid)
                if idx is not None:
                    excluded_idx.add(idx)
            if exclude_session is not None:
                for idx in range(n):
                    if self._records[idx].session_id == exclude_session:
                        excluded_idx.add(idx)

            if self._kind == "cpu":
                scores = self._keys[:n] @ q  # (n,)
                hits = self._collect_hits(scores, top_k, min_similarity, excluded_idx)
            else:
                import torch

                with torch.inference_mode():
                    qt = torch.as_tensor(
                        q, dtype=torch.float32, device=self._device
                    )
                    scores_t = torch.mv(self._keys[:n], qt)
                scores = scores_t.detach().to("cpu").numpy()
                hits = self._collect_hits(scores, top_k, min_similarity, excluded_idx)
            if hits:
                self._total_hits += len(hits)
            return hits

    def _collect_hits(
        self,
        scores: np.ndarray,
        top_k: int,
        min_similarity: float,
        excluded_idx: set[int],
    ) -> list[CacheHit]:
        n = scores.shape[0]
        mask = np.ones(n, dtype=bool)
        if excluded_idx:
            mask[np.fromiter(excluded_idx, dtype=np.int64)] = False
        valid = np.flatnonzero(mask)
        if valid.size == 0:
            return []
        valid_scores = scores[valid]
        k = min(top_k, valid.size)
        if k == valid.size:
            order_local = np.argsort(-valid_scores)
        else:
            part = np.argpartition(-valid_scores, k - 1)[:k]
            order_local = part[np.argsort(-valid_scores[part])]
        hits: list[CacheHit] = []
        for local in order_local:
            sim = float(valid_scores[local])
            if sim < min_similarity:
                break  # 已按降序排列
            hits.append(CacheHit(self._records[int(valid[local])], sim))
        return hits

    async def search_async(
        self,
        query,
        top_k: int = 1,
        min_similarity: float = 0.0,
        **kwargs,
    ) -> list[CacheHit]:
        """把矩阵运算放到线程池，避免阻塞事件循环（结果与 search 一致）。"""
        return await asyncio.to_thread(
            self.search, query, top_k, min_similarity, **kwargs
        )

    # ------------------------------------------------------------------ 生命周期

    def save(self, path: Optional[str] = None) -> Path:
        """原子地保存到目录：records.jsonl + keys.npy + manifest.json。"""
        if self.read_only:
            raise StoreError("缓存库处于只读模式，禁止保存")
        with self._lock:
            target = Path(path or self.config.path or "")
            if not str(target):
                raise StoreError("未配置 cache.path，无法保存")
            target.mkdir(parents=True, exist_ok=True)

            if self._kind == "cpu":
                keys_out = self._keys[: self._count].copy()
            else:
                keys_out = self._keys[: self._count].detach().to("cpu").numpy().copy()

            records_tmp = target / "records.jsonl.tmp"
            keys_tmp = target / "keys.npy.tmp"
            manifest_tmp = target / "manifest.json.tmp"

            with open(records_tmp, "w", encoding="utf-8", newline="\n") as fh:
                for rec in self._records:
                    json.dump(
                        {
                            "id": rec.id,
                            "text": rec.text,
                            "session_id": rec.session_id,
                            "step_index": rec.step_index,
                            "token_count": rec.token_count,
                            "timestamp": rec.timestamp,
                            "metadata": rec.metadata,
                        },
                        fh,
                        ensure_ascii=False,
                    )
                    fh.write("\n")

            with open(keys_tmp, "wb") as fh:
                np.save(fh, keys_out, allow_pickle=False)

            manifest = {
                "format": _FORMAT,
                "version": _VERSION,
                "dim": self.dim,
                "count": self._count,
                "capacity": self._capacity,
                "model_id": self.model_id,
                "device_hint": self._device,
                "probe": dict(self.probe_meta),
                "dtype": "float32",
                "created_at": self._created_at,
                "updated_at": time.time(),
            }
            with open(manifest_tmp, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, ensure_ascii=False, indent=2)

            os.replace(records_tmp, target / "records.jsonl")
            os.replace(keys_tmp, target / "keys.npy")
            os.replace(manifest_tmp, target / "manifest.json")

            self.config.path = str(target)
            self._adds_since_save = 0
            self._autosave_broken = False
            self._updated_at = manifest["updated_at"]
            LOGGER.debug("StepCache 缓存已保存: %s (%d 条)", target, self._count)
            return target

    @classmethod
    def open(
        cls,
        path: str,
        dim: int,
        config: Optional[CacheConfig] = None,
        *,
        probe_meta: Optional[dict[str, Any]] = None,
        model_id: Optional[str] = None,
        device: str = "cpu",
    ) -> "CacheStore":
        """目录存在则加载，否则创建空索引（不立即写盘）。"""
        p = Path(path)
        if (p / "manifest.json").exists():
            return cls.load(
                p,
                dim=dim,
                config=config,
                probe_meta=probe_meta,
                model_id=model_id,
                device=device,
            )
        cfg = replace(config or CacheConfig(), path=str(p))
        return cls(dim, cfg, probe_meta=probe_meta, model_id=model_id, device=device)

    @classmethod
    def load(
        cls,
        path: str,
        dim: Optional[int] = None,
        config: Optional[CacheConfig] = None,
        *,
        probe_meta: Optional[dict[str, Any]] = None,
        model_id: Optional[str] = None,
        device: str = "cpu",
    ) -> "CacheStore":
        p = Path(path)
        manifest_path = p / "manifest.json"
        records_path = p / "records.jsonl"
        keys_path = p / "keys.npy"
        if not manifest_path.exists():
            raise StoreError(f"目录中没有 manifest.json: {p}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StoreError(f"manifest.json 读取失败: {exc}") from exc
        if manifest.get("format") != _FORMAT:
            raise StoreError(f"不是 StepCache 缓存目录: {p}")
        if int(manifest.get("version", 0)) != _VERSION:
            raise StoreError(
                f"缓存格式版本不兼容: {manifest.get('version')} != {_VERSION}"
            )
        file_dim = int(manifest.get("dim", 0))
        if file_dim <= 0:
            raise StoreError("manifest.json 缺少有效 dim")
        if dim is not None and int(dim) != file_dim:
            raise DimensionMismatchError(
                f"当前模型草图维度 {dim} 与缓存索引维度 {file_dim} 不一致；"
                "请使用同一 probe 配置或更换 cache.path"
            )
        # 键空间参数必须一致（sketch_dim/seed/probe_k），否则旧键全部失配。
        saved_probe = dict(manifest.get("probe") or {})
        if probe_meta:
            for key in ("sketch_dim", "sketch_seed", "probe_k"):
                if key in probe_meta and key in saved_probe:
                    if saved_probe[key] != probe_meta[key]:
                        raise ConfigMismatchError(
                            f"缓存库 probe.{key}={saved_probe[key]} 与当前配置 "
                            f"{probe_meta[key]} 不一致；键空间已改变，请更换 "
                            "cache.path 或重建缓存库"
                        )
        if not records_path.exists() or not keys_path.exists():
            raise StoreError(f"缓存目录缺少 records.jsonl 或 keys.npy: {p}")

        cfg = replace(config or CacheConfig(), path=str(p))
        store = cls(
            file_dim,
            cfg,
            probe_meta=saved_probe or probe_meta,
            model_id=model_id or manifest.get("model_id"),
            device=device,
        )
        saved_model = manifest.get("model_id")
        if model_id and saved_model and str(model_id) != str(saved_model):
            LOGGER.warning(
                "缓存索引由模型 %r 写入，当前模型为 %r；键空间可能不兼容",
                saved_model,
                model_id,
            )

        records: list[CacheRecord] = []
        line_no = 0
        try:
            with open(records_path, "r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    records.append(
                        CacheRecord(
                            id=int(raw["id"]),
                            text=str(raw["text"]),
                            session_id=str(raw.get("session_id", "")),
                            step_index=int(raw.get("step_index", 0)),
                            token_count=int(raw.get("token_count", 0)),
                            timestamp=float(raw.get("timestamp", 0.0)),
                            metadata=dict(raw.get("metadata") or {}),
                        )
                    )
        except Exception as exc:
            raise StoreError(
                f"records.jsonl 读取失败（第 {line_no} 行）：{exc}"
            ) from exc

        try:
            keys = np.load(keys_path, allow_pickle=False)
        except Exception as exc:
            raise StoreError(f"keys.npy 读取失败: {exc}") from exc
        if keys.ndim != 2 or keys.shape[1] != file_dim:
            raise StoreError(f"keys.npy 形状 {keys.shape} 与 dim={file_dim} 不一致")
        if keys.shape[0] != len(records):
            raise StoreError(
                f"keys.npy 条数 {keys.shape[0]} 与 records 条数 {len(records)} 不一致"
            )
        if len(records) > 0:
            keys = keys.astype(np.float32, copy=False)
            norms = np.linalg.norm(keys, axis=1)
            if not np.all(np.isfinite(norms)) or np.any(norms < 1e-6):
                raise StoreError("keys.npy 包含非法向量（NaN/Inf 或零向量）")
            # 防御性重新归一化，保证旧文件/手工文件也按余弦检索。
            keys = keys / norms[:, None]

        count = len(records)
        store._alloc = max(
            _MIN_ALLOC,
            min(store._capacity, 1 << max(0, (max(count, 1) - 1).bit_length())),
        )
        store._keys = store._alloc_keys(store._alloc)
        store._ts = np.zeros(store._alloc, dtype=np.float64)
        loaded = count
        if count > store._capacity:
            # 配置容量收缩：先按时间戳保留最新的 capacity 条。
            order = np.argsort([r.timestamp for r in records])[-store._capacity:]
            records = [records[int(i)] for i in sorted(order)]
            keys = keys[sorted(order.tolist())]
            loaded = len(records)
            LOGGER.warning(
                "缓存目录条数 %d 超过配置容量 %d，已按时间戳保留最新 %d 条",
                count,
                store._capacity,
                loaded,
            )
        for idx, rec in enumerate(records):
            store._records.append(rec)
            store._ts[idx] = rec.timestamp
            store._id_to_idx[rec.id] = idx
            if store.config.dedupe_on_write:
                store._text_to_id[rec.text] = rec.id
            if store._kind == "cpu":
                store._keys[idx] = keys[idx]
            else:
                import torch

                store._keys[idx] = torch.as_tensor(
                    keys[idx], dtype=torch.float32, device=store._device
                )
        store._count = loaded
        store._next_id = max((r.id for r in records), default=0) + 1
        store._created_at = float(manifest.get("created_at", time.time()))
        store._updated_at = float(manifest.get("updated_at", store._created_at))
        return store

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"CacheStore(dim={self.dim}, count={self._count}/{self._capacity}, "
            f"device={self._device!r}, read_only={self.read_only}, "
            f"path={self.config.path!r})"
        )


def _isfinite_or_zero(value: float) -> bool:  # pragma: no cover
    return math.isfinite(value) or value == 0.0

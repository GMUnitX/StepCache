# StepCache · 步骤级输出缓存，面向 vLLM 的推理扩展

**优化算力成本，构建高效智能**

StepCache 是 [StepMem](https://github.com/GMUnitX/StepMem) 思路的 vLLM 生产化迁移。它在模型自回归生成过程中，通过模型自身的**下一个 token 输出分布**切分步骤；在每个新步骤的首 token 处，以该步骤的**输出意图**为键检索步骤级输出缓存。命中且通过门控时，缓存内容被**直接注入可见回复与上下文**——该段输出不再由模型逐 token 重新生成，从而节省解码算力。

```text
用户请求 → StepCache 编排层 → vLLM（连续批处理 + 前缀缓存，原样保留）
                │
                ├─ 每 token：获取 top-K logprobs → 输出分布草图
                ├─ 相邻意图余弦 < 阈值 → 步骤边界
                ├─ 新步骤首 token → 以意图草图检索缓存库
                ├─ 命中 → 中止+重提：注入缓存文本
                └─ 未命中 → 继续生成；步骤结束 → 写入模式下入库
```

由于缓存键与被缓存内容都来自模型自身历史生成，且未命中部分的生成保持原有随机性，模型并未丧失创造力；同时命中内容无需逐 token 重生成。**生产环境用少量但覆盖广的 (prompt → output) 数据预热缓存库，即可在重复意图下节省大量解码算力；也可作为热拔插补丁临时固定某些输出。**

---

## 1. 核心能力

- **双模式**：写入模式（步骤入库）与只读模式（只检索）；**两种模式都能召回**，召回内容进入回复与上下文，实现输出缓存命中
- **非等待模式**：检索发起时不中止请求，继续生成至多 `max_hold_tokens`（默认 1）个 token 且**暂扣不下发**；检索结果返回时——命中则丢弃暂扣 token、注入缓存内容；未命中则释放暂扣 token 继续生成；暂扣满仍未返回则中止请求等待检索结果。**非等待模式（默认）确保了在常规环境下（检索比生成快时），检索不会造成额外延时**。等待模式则暂停生成直到检索返回
- **容量淘汰**：容量上限默认 100000 条；超限时按时间戳从旧到新淘汰（配合召回刷新）
- **按时间清理**：`purge_before(cutoff)` 单次删除早于某时间的全部条目
- **异构设备**：检索（缓存库矩阵运算）与步骤切分（草图/余弦）可分别指定 CPU/GPU，默认继承模型设备；CPU 走 NumPy+BLAS，CUDA 走 torch
- **阈值校准**：基于草图余弦的 `calibrate`，输出相邻/同 prompt/跨 prompt 分位数与建议阈值，但仍然需要人工校准

---

## 2. 安装

```bash
pip install -e .            # 核心依赖 numpy/torch/transformers；本地引擎可用

pip install -e ".[vllm]"    # 生产：安装 vLLM（Linux + CUDA）
pip install -e ".[dev]"     # 开发依赖
```

vLLM 是**可选**依赖：未安装时 `engine.kind="local"`（本地 transformers 引擎）可用于测试与小规模部署；`engine.kind="auto"` 在可导入 vLLM 时优先使用 vLLM。

**vLLM 版本支持面**：

| vLLM 版本 | 引擎 | 支持情况 |
|---|---|---|
| 0.6.4 – 0.34.0 | V1 (`AsyncLLM`) | ✅ 主要路径；0.10.1+ 的 abort 会在生成器上投递 `finish_reason=abort`，0.7.x–0.9.2 由适配器取消生成任务收尾 |
| 0.4.0 – 0.6.3 | V0 (`AsyncLLMEngine`) | ✅ 回退路径（`prompt_token_ids=` 旧参数） |
| 0.11.0+ | V0 已删除 | 仅剩 V1，天然支持 |

未覆盖的版本会得到明确的 `EngineNotSupportedError`，而不是静默失败。

---

## 3. 快速开始

### 3.1 生产部署（vLLM + 写入模式 + 非等待）

```python
import asyncio
from stepcache import (
    StepCacheAsyncEngine, StepCacheConfig, EngineConfig,
    SteppingConfig, RetrievalConfig, CacheConfig, DevicesConfig, ProbeConfig,
)

cfg = StepCacheConfig(
    engine=EngineConfig(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        kind="vllm",
        # 直接透传 AsyncEngineArgs 参数：
        kwargs={"gpu_memory_utilization": 0.85, "max_num_seqs": 32},
    ),
    probe=ProbeConfig(probe_k=20, sketch_dim=1024),
    stepping=SteppingConfig(boundary_threshold=0.50, min_step_tokens=2),
    retrieval=RetrievalConfig(
        enabled=True,
        threshold=0.90,
        min_score_margin=0.0,
        mode="nonwait",          # 非等待模式
        max_hold_tokens=1,       # 检索挂起期间至多再生成 1 个 token（暂扣）
        timeout_seconds=10.0,
        max_inject_tokens=4096,
    ),
    cache=CacheConfig(path="./stepcache_store", capacity=100_000),
    devices=DevicesConfig(stepping="inherit", retrieval="inherit"),  # 默认随模型
    sampling={"max_new_tokens": 4096, "do_sample": True, "temperature": 0.7},
)

async def main():
    async with StepCacheAsyncEngine(cfg) as engine:
        result = await engine.chat("用三句话解释什么是输出缓存。")
        print(result.text)
        for inj in result.injections:
            print(f"注入 #{inj.record_id} sim={inj.similarity:.3f}: {inj.text!r}")
        print(result.stats)

asyncio.run(main())
```

### 3.2 预热缓存库（生产关键步骤）

```python
# 方式一：已知 (prompt → output) 数据对——只做一次 1-token 前向取键，不生成答案
result = await engine.seed_from_pairs(
    "seed_pairs.jsonl",       # {"prompt": ..., "output": ...} 每行一条
    use_chat_template=True,
)
print(result.stats)

# 方式二：只有 prompt 清单——写入模式真实生成并按步骤入库
await engine.warmup(["什么是光合作用？", "9 的平方是多少？"])
```

> **键一致性**：预热与线上服务必须使用相同的模型。更换后需重建缓存库。

### 3.3 只读服务

```python
serve_cfg = StepCacheConfig(
    engine=EngineConfig(model="Qwen/Qwen2.5-0.5B-Instruct", kind="vllm"),
    cache=CacheConfig(path="./stepcache_store", read_only=True),
    retrieval=RetrievalConfig(
        enabled=True, threshold=0.90, min_score_margin=0.00,
        mode="nonwait",
    ),
)
```

只读模式允许加载、检索、注入；禁止写入/清空/保存/按时间清理。内存中的时间戳刷新仍然生效（不落盘）。

### 3.4 同步 API（脚本 / CLI / 离线测试）

```python
from stepcache import StepCacheEngine

with StepCacheEngine(cfg) as engine:      # 后台事件循环线程驱动异步核心
    result = engine.chat("9 的平方是多少？")
    print(result.text, result.stats)
    for event in engine.stream_chat("讲讲步骤缓存"):
        ...                                # 同步事件迭代
```

### 3.5 流式事件

```python
from stepcache import TokenEvent, RetrievalEvent, InjectionEvent, DoneEvent

async for event in engine.stream_chat("介绍一下长期记忆。"):
    if isinstance(event, TokenEvent):
        print(event.text, end="", flush=True)
    elif isinstance(event, RetrievalEvent):
        print(f"\n[检索 {'命中' if event.accepted else '放弃'} "
              f"sim={event.similarity} held={event.held_tokens}]", flush=True)
    elif isinstance(event, InjectionEvent):
        print(event.text, end="", flush=True)   # 注入文本是可见输出的一部分
    elif isinstance(event, DoneEvent):
        print("\n", event.result.stats)
```

> **重要**：`InjectionEvent.text` 属于可见输出，流式消费方必须打印/追加它；`DoneEvent.result.text` 已包含完整输出。

### 3.6 OpenAI 兼容服务

见 [examples/cache_service.py](examples/cache_service.py)（FastAPI，`/v1/chat/completions` 流式/非流式），直接以 StepCacheAsyncEngine 为后端。

### 3.7 CLI

```bash
# 交互式对话（默认持久化到 ~/.stepcache/cache）
stepcache chat --model Qwen/Qwen2.5-0.5B-Instruct --show-steps

# 单次生成（非等待模式）
stepcache generate --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "9 的平方是多少？" \
  --retrieval-mode nonwait --max-hold-tokens 1

# 预热
stepcache seed --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset seed_pairs.jsonl --cache ./stepcache_store

# 按时间清理（ISO 时间或 Unix 秒）
stepcache purge --cache ./stepcache_store --before 2026-12-01T00:00:00

# 统计
stepcache stats --cache ./stepcache_store

# 阈值校准
stepcache calibrate --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "解释什么是机器学习。" --prompt "写一个快排。" \
  --target-step-tokens 8
```

`chat` 内置命令：`/reset`、`/stats`、`/save`、`/purge <ISO时间>`、`/exit`。

---

## 4. 工作流程

一次生成由编排层驱动为若干次引擎请求（原始提交 + 每次"中止+重提"）：

1. 提交请求（携带 `logprobs=K`），逐 token 消费输出；
2. 每 token：logprobs → 哈希草图 D；跟踪器以相邻 D 的余弦判定步骤边界；
3. **边界出现**（新步骤首 token s 下发后）：以 D[s−1] 为键发起检索；
   - **等待模式**：中止请求 → 等检索 → 命中则重提（prompt = 已提交上下文 + 缓存文本），未命中则重提原上下文继续；
   - **非等待模式**：不中止，继续生成至多 `max_hold_tokens` 个 token（暂扣不下发）。检索结果先返回则立即裁决；暂扣满则中止并等待。命中 → 丢弃暂扣 token（跟踪器回滚到检索发起时的快照）、注入缓存文本、重提；未命中 → 释放暂扣 token 继续生成（请求未被中止时无需重提）；
4. 生成结束（EOS / 长度 / 停止串）：关闭最后一步（写入模式入库；首个步骤永不入库）；若检索仍挂起则取消之并释放暂扣 token；
5. 每次重提的 prompt 是完整已提交上下文——vLLM 前缀缓存复用共享前缀（被中止请求的 KV 块按内容哈希保留在缓存表中），重提近乎免费。

### 4.1 检索门控

```text
top1_similarity > threshold
top1_similarity - top2_similarity >= min_score_margin（启用时）
```

通过后缓存文本经净化 → 去重首 token 前缀（`strip_first_token`）→ 加 `prefix`/`suffix` → 截断到 `max_inject_tokens` → 写入可见回复与上下文。检索失败（异常/超时）一律按未命中处理，生成不中断；超时后迟到的命中仍会刷新条目时间戳，但不再注入。

### 4.2 写入与入库规则

- 写入模式（`cache.read_only=False`）下，关闭的步骤（非首个步骤、文本非空、长度 ≥ `min_tokens_to_store`）以 D[步骤首 token] 为键入库；
- **单次回复的首个步骤永不入库**（它只作为首次检索的键）；
- **注入内容永不入库**：注入文本进入 prompt（重提），从不进入生成 token 流；
- `dedupe_on_write=True` 可按文本精确去重（默认关，保持多键入库行为）；
- 入库失败只记录日志，不中断生成。

---

## 5. 配置与默认值

### 5.1 `SteppingConfig`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `boundary_threshold` | `0.50` | 相邻决策点草图余弦低于该值切分；**务必按模型 calibrate** |
| `min_step_tokens` | `1` | 步骤最短 token 数 |
| `max_step_tokens` | `0` | 0 不限制；>0 超长强制切分 |

### 5.2 `ProbeConfig`（键空间，入库后不可更改）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `probe_k` | `20` | 每 token 请求的 top-K logprobs（≤ 引擎 max_logprobs，自动设置） |
| `sketch_dim` | `1024` | 哈希投影维度（float32 下每键 4KB） |
| `sketch_seed` | 固定值 | splitmix64 种子；跨进程必须一致，改动即键空间失效 |

### 5.3 `RetrievalConfig`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `True` | 是否检索 |
| `threshold` | `0.90` | top-1 相似度大于才注入 |
| `min_score_margin` | `0.0` | top1-top2 差距下限；0 关闭 |
| `max_inject_tokens` | `4096` | 单次注入上限 |
| `prefix` / `suffix` | `""` | 注入文本装饰（同时出现在回复与上下文） |
| `strip_first_token` | `True` | 去掉与步骤首 token 重复的前缀 |
| `exclude_last_written` | `False` | 排除刚入库步骤，防自激 |
| `exclude_injected` | `False` | 同一记录单次生成只注入一次 |
| `exclude_session` | `False` | 排除本会话写入的步骤 |
| `retrieve_on_initial_step` | `True` | 首步骤立即检索 |
| `mode` | `"nonwait"` | `"wait"` 等待 / `"nonwait"` 非等待 |
| `max_hold_tokens` | `1` | 非等待模式暂扣上限 |
| `timeout_seconds` | `10.0` | 检索超时，按未命中处理 |

### 5.4 `CacheConfig`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `path` | `None` | 持久化目录 |
| `capacity` | `100000` | 容量上限；超限按时间戳从旧到新淘汰 |
| `autosave` / `save_every` | `True` / `64` | 自动落盘频率 |
| `min_tokens_to_store` | `1` | 过短步骤不入库 |
| `store_final_step` | `True` | 保存最后一步 |
| `read_only` | `False` | 只读模式 |
| `skip_special_tokens` | `True` | 解码跳过特殊 token |
| `sanitize_special_tokens` | `True` | 入库/注入前净化特殊 token 字符串 |
| `extra_special_tokens` | `()` | 自定义特殊串 |
| `dedupe_on_write` | `False` | 按文本精确去重 |

内存占用估算：`capacity × sketch_dim × 4` 字节（键矩阵）+ 文本。默认 100000 × 1024 × 4 ≈ 400MB。

### 5.5 `DevicesConfig`（异构模式）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `stepping` | `"inherit"` | 步骤切分设备：继承模型 / `cpu` / `cuda[:n]` |
| `retrieval` | `"inherit"` | 检索设备：同上 |

### 5.6 `EngineConfig`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `kind` | `"auto"` | `auto` / `vllm` / `local` |
| `model` | `""` | 模型名或本地目录 |
| `max_model_len` | `None` | 上下文上限（默认引擎自定） |
| `kwargs` | `{}` | 透传引擎构造参数（vLLM: `AsyncEngineArgs`） |
| `device` / `dtype` / `torch_threads` | — | 仅 `local` 引擎使用 |

### 5.7 `SamplingConfig`

与 StepMem 字段一致（`max_new_tokens` / `temperature` / `top_p` / `top_k` / `min_p` / `repetition_penalty` / `no_repeat_ngram_size` / `seed` / `stop_strings` / `eos_token_ids`）。注意：

- vLLM 路径下 `no_repeat_ngram_size` 非 0 会得到明确错误（公开 API 无等价能力，不静默忽略）；`local` 引擎完整支持；
- vLLM 路径下 top_k / min_p 的禁用值在版本间有差异（0.4.x 用 -1，0.9.2+ 用 0）——StepCache 禁用时不传该字段，交给引擎默认值。

---

## 6. 缓存库与持久化

```text
stepcache_store/
├── manifest.json     # format/version/dim/capacity/model_id/probe 参数/时间戳
├── records.jsonl     # CacheRecord（id/text/session_id/step_index/timestamp/metadata）
└── keys.npy          # (N, sketch_dim) float32，已 L2 归一化
```

- 写入时键归一化，检索即内积（等价余弦）；
- 保存采用临时文件 + `os.replace`，manifest 最后替换作为提交标记；
- 加载校验维度、条数、零向量/NaN，并防御性重新归一化；
- 加载时校验 probe 参数（sketch_dim/seed/probe_k），不一致报 `ConfigMismatchError`（键空间已变）；
- 配置容量收缩时按时间戳保留最新条目；
- 只读模式下 `add/clear/save/purge/evict/delete` 全部拒绝；`touch` 仅内存生效。

```python
from stepcache import CacheStore, CacheConfig

store = CacheStore(1024, CacheConfig(capacity=100_000))
record = store.add(sketch, "步骤原文", session_id="s1", timestamp=time.time())
store.touch(record.id)                     # 召回刷新
store.purge_before(cutoff)                 # 按时间清理
hits = store.search(query_sketch, top_k=2, exclude_ids={...})
store.save("./stepcache_store")
```

---

## 7. 阈值校准

```bash
stepcache calibrate --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "解释什么是机器学习。" \
  --prompt "写一个 Python 反转链表函数。" \
  --target-step-tokens 8
```

输出相邻 token 草图余弦分位数 → 建议 `boundary_threshold`（按 100/target_step_tokens 分位数，约每 target 个 token 切一刀）；同 prompt / 跨 prompt 成对余弦分位数 → 建议 `retrieval_threshold`（同 prompt p95 且不低于跨 prompt p99），并报告分离度。

> 生产环境应结合命中率/误注率手工微调。

---

## 8. 生产部署要点

1. **先校准再上线**：`boundary_threshold` 与 `threshold` 都依赖模型；用 calibrate 的建议值起步，结合业务准确率调整。
2. **预热**：用 `seed_from_pairs`（已知问答对，成本低）+ `warmup`（真实生成）填充缓存库。
3. **容量规划**：`capacity × sketch_dim × 4B` 键矩阵 + 文本；淘汰按时间戳从旧到新，召回自动续期。
4. **检索设备**：大容量（≥ 5 万条）+ 高 QPS 建议 `devices.retrieval="cuda"`；否则 CPU 检索（BLAS）在 10 万条量级单次检索约 10–30ms，检索发生在步骤边界（约每 5–10 token 一次）。
5. **并发**：每个请求一个会话任务，引擎侧连续批处理不受影响；缓存库读写有锁，检索走线程池不阻塞事件循环。
6. **失败语义**：检索异常/超时 → 未命中继续；入库失败 → 日志记录继续；单个请求异常不影响其他会话；引擎请求在异常/中止路径全部显式 abort，无僵尸生成。
7. **停止串**：传给引擎（vLLM `stop`），最终文本由编排层统一裁剪；触发停止的 token 不进入入库步骤文本。
8. **多进程**：单个缓存目录建议单写者（多进程同时写同一目录未加文件锁）；多读可配合只读模式。

---

## 9. 项目结构

```text
stepcache/
├── __init__.py        # 公共 API
├── config.py          # 配置与校验
├── types.py           # 结果、记录、流式事件
├── sketch.py          # logprobs → 哈希草图；余弦（NumPy/torch）
├── stepping.py        # 步骤状态机（含快照/回滚）
├── sampling.py        # 本地引擎采样器
├── store.py           # 缓存库：容量/淘汰/清理/持久化/CPU+GPU 后端
├── orchestrator.py    # 请求编排：等待/非等待、中止+重提、注入、事件
├── engine.py          # 异步核心 + 同步门面 + 预热写入 + 校准入口
├── calibrate.py       # 阈值校准
├── cli.py             # chat / generate / seed / purge / stats / calibrate
├── errors.py
├── utils.py
└── adapters/
    ├── base.py        # 适配器契约
    ├── local.py       # 本地 transformers 引擎（离线测试/小规模部署）
    └── vllm_adapter.py# vLLM 跨版本适配（公开 API only）
examples/
├── basic_generate.py
├── cache_service.py   # FastAPI OpenAI 兼容服务
├── persistent_cache.py
├── seed_and_warmup.py
└── concurrency_demo.py
tests/test_stepcache.py # 64 项离线测试（tiny GPT-2，无需 vLLM/联网）
```

---

## 10. 测试

```bash
python -m unittest discover -s tests -v     # 离线：无需 vLLM / GPU / 联网
```

覆盖 64 项：

- 草图：确定性、top-K 截断、零向量语义、Logprob 对象兼容
- 步骤状态机：初始步骤、阈值边界、最短/最长步骤、探针缺失、快照回滚
- 缓存库：写入/检索/排除/容量淘汰（最旧时间戳）/召回刷新/按时间清理/持久化往返/只读守卫/去重/容量收缩加载/参数失配拒绝
- 配置：嵌套 dict、未知字段拒绝、store 别名兼容、JSON 往返、校验
- 端到端（本地引擎，真实前向 + 真实 logprobs）：
  - 基础生成、写入入库（首个步骤不入库）、只读不写、预算与停止串、chat template
  - 等待模式：预热命中注入、流式注入事件、未命中、exclude_injected、写入模式召回不重复入库、持久化 + 只读召回
  - 非等待模式：命中丢弃暂扣并注入、未命中释放、暂扣满等待后命中/超时未命中、暂扣期间不下发
  - 本地适配器：logprobs 形态、前缀缓存复用、中止收尾
  - 同步门面：chat/seed/purge/save、上下文管理器落盘、warmup
  - 并发：并行会话共享缓存库、12 路压力、容量淘汰下并发写
- 校准：profile + 校准报告

另有不变量模糊测试（30 组随机配置 × 4 并发会话）：流式拼接 == 最终文本、事件数 == 提交 token 数、**注入位置与生成 token 位置不相交**、容量上限不破。

---

## 11. 已知限制

- 步骤边界与检索键的语义与 StepMem（隐藏状态）不同：键是"步骤首 token 被采样前的输出意图"；两者不能混用缓存库。
- 高 QPS 场景请用 CUDA 检索后端。
- 单缓存目录单写者；跨进程并发写同一目录未提供文件锁。
- 非等待模式的"至多 n 个 token"以编排层消费为准：中止在引擎侧生效前的在途 token 会被丢弃（不计入暂扣）。

---

## 12. 常见问题

**Q: 和 StepMem 的关系？**
同一思路（内部信号切分步骤 + 步骤键检索 + 可见注入）的生产化迁移：探针换成输出分布、注入换成中止+重提、新增非等待/容量淘汰/时间戳清理/异构设备；去除记忆蒸馏，仅保留写入与只读模式。缓存库互不兼容（键空间不同）。

**Q: 非等待模式的收益是什么？**
等待模式在检索期间该请求暂停（引擎侧无浪费，但流式有停顿）；非等待模式用至多 n 个暂扣 token 的窗口吸收检索延迟：命中时丢弃 n 个 token 换取整段输出的跳过，未命中时零成本释放。检索延迟 < n 个 token 的生成耗时时，流式体验无停顿。

**Q: 会话内的步骤能被同会话后续生成召回吗？**
能（`exclude_session=False` 默认）。刚入库的步骤被 `exclude_last_written` 排除以防自激。

**Q: 缓存库可以换模型复用吗？**
不可以。键空间绑定 probe 参数与模型（manifest 记录 model_id，不匹配告警；probe 参数不匹配直接报错）。

**Q: 命中率怎么评估？**
`GenerationStats` 提供 `retrievals / injections / cache_hits / discarded_tokens / resubmissions / prefix_cache_reuse_tokens`；`engine.stats()` 提供库级 `total_adds / total_evictions / total_hits / total_recalls`。

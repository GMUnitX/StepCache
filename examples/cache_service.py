"""示例：OpenAI 兼容的流式缓存服务（FastAPI）。

以 StepCacheAsyncEngine 为后端提供 /v1/chat/completions，支持流式与非流式。
生产部署：

    uvicorn examples.cache_service:app --host 0.0.0.0 --port 8000

需要安装 fastapi 与 uvicorn（pip install -e ".[dev]"）。
"""

from __future__ import annotations

import argparse
import os
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from stepcache import (
    CacheConfig,
    DevicesConfig,
    DoneEvent,
    EngineConfig,
    InjectionEvent,
    RetrievalConfig,
    StepCacheAsyncEngine,
    StepCacheConfig,
    SteppingConfig,
    TokenEvent,
)

MODEL = os.environ.get("STEPCACHE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
CACHE_PATH = os.environ.get("STEPCACHE_CACHE", "./stepcache_store")
READ_ONLY = os.environ.get("STEPCACHE_READONLY", "0") == "1"

CONFIG = StepCacheConfig(
    engine=EngineConfig(
        model=MODEL,
        kind="vllm",
        kwargs={"gpu_memory_utilization": 0.85},
    ),
    stepping=SteppingConfig(boundary_threshold=0.50, min_step_tokens=2),
    retrieval=RetrievalConfig(
        enabled=True,
        threshold=float(os.environ.get("STEPCACHE_THRESHOLD", "0.90")),
        mode=os.environ.get("STEPCACHE_MODE", "nonwait"),
        max_hold_tokens=1,
        timeout_seconds=8.0,
    ),
    cache=CacheConfig(path=CACHE_PATH, capacity=100_000, read_only=READ_ONLY),
    devices=DevicesConfig(stepping="inherit", retrieval="inherit"),
)

app = FastAPI(title="StepCache", version="1.0.0")
engine: StepCacheAsyncEngine | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = Field(default=512, ge=1, le=8192)
    user: str | None = None


@app.on_event("startup")
async def _startup() -> None:
    global engine
    engine = await StepCacheAsyncEngine(CONFIG).start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    global engine
    if engine is not None:
        await engine.aclose()
        engine = None


@app.get("/health")
async def health() -> dict[str, Any]:
    if engine is None:
        return {"status": "starting"}
    stats = await engine.stats()
    return {"status": "ok", "cache_count": stats["count"], "capacity": stats["capacity"]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    assert engine is not None
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    messages = [m.model_dump() for m in req.messages]
    sampling = {
        "max_new_tokens": req.max_tokens,
        "temperature": req.temperature,
        "top_p": req.top_p,
    }

    if not req.stream:
        result = await engine.chat(messages, sampling=sampling)
        return JSONResponse(
            {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": result.stats.prompt_tokens,
                    "completion_tokens": result.stats.generated_tokens,
                    "total_tokens": result.stats.prompt_tokens
                    + result.stats.generated_tokens,
                },
                "stepcache": {
                    "injections": len(result.injections),
                    "cache_hits": result.stats.cache_hits,
                    "discarded_tokens": result.stats.discarded_tokens,
                },
            }
        )

    async def sse() -> AsyncIterator[str]:
        # 先发 role 片段（OpenAI 风格），再逐事件下发增量。
        def _chunk(delta: dict[str, Any], finish: str | None = None) -> str:
            import json

            payload = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish}
                ],
            }
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield _chunk({"role": "assistant", "content": ""})
        async for event in engine.stream_chat(messages, sampling=sampling):
            if isinstance(event, (TokenEvent, InjectionEvent)):
                if event.text:
                    yield _chunk({"content": event.text})
            elif isinstance(event, DoneEvent):
                result = event.result
        yield _chunk({}, finish="stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)

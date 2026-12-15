"""OpenAI-style endpoints: raw completions with server-sent-event streaming, and chat completions with tool calling.

    ENGINE=chunked-prefill uv run uvicorn llm_serve_mlx.server:app --port 8000
"""
from __future__ import annotations

import json
import os
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .chat import parse, render
from .engine import ENGINES

app = FastAPI(title="llm-serve-mlx")
engine = ENGINES[os.environ.get("ENGINE", "naive")]()


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 128


class ChatRequest(BaseModel):
    messages: list[dict]
    tools: list[dict] | None = None
    max_tokens: int = 1024
    model: str | None = None  # accepted for OpenAI-client compatibility; the server runs one model


@app.get("/health")
def health() -> dict:
    return {"ok": True, "engine": engine.name}


@app.post("/v1/completions")
async def completions(req: CompletionRequest) -> StreamingResponse:
    async def events():
        async for tok in engine.generate(req.prompt, req.max_tokens):
            if tok.done:
                yield "data: [DONE]\n\n"
                return
            yield f"data: {json.dumps({'text': tok.text})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest) -> dict:
    """Non-streaming OpenAI-style chat with tool calling, so agents and OpenAI clients can use this server."""
    prompt = render(engine.tok, req.messages, req.tools)
    text, n = "", 0
    async for tok in engine.generate(prompt, req.max_tokens):
        if tok.done:
            break
        text += tok.text
        n += 1
    msg = parse(text)
    finish = "tool_calls" if msg.get("tool_calls") else ("length" if n >= req.max_tokens else "stop")
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
            "model": req.model or engine.name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(engine.tok.encode(prompt)), "completion_tokens": n}}

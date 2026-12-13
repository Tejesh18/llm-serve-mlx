"""OpenAI-style completions endpoint with server-sent-event streaming.

    ENGINE=naive uv run uvicorn llm_serve_mlx.server:app --port 8000
"""
from __future__ import annotations

import json
import os

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .engine import ENGINES

app = FastAPI(title="llm-serve-mlx")
engine = ENGINES[os.environ.get("ENGINE", "naive")]()


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 128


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

"""My own continuous-batching scheduler with chunked prefill, built from mlx-lm's model and KV-cache primitives
(not its BatchGenerator).

Every iteration of the loop does two things:

    1. prefill   a bounded slice (PREFILL_CHUNK tokens) of the oldest waiting prompt. When a prompt finishes, its first
                 token is streamed right away (that is the time to first token) and its KV cache is merged into the
                 running batch.
    2. decode    one token for every running request, in a single batched forward pass.

Why chunked: if a long prompt were processed in one go, every running request would stall until it finished; if
prompts were only processed when the batch is idle, newcomers would wait. Bounding prefill per step keeps both moving.
Finished requests are filtered out of the batch cache, so memory is freed as soon as a request completes.
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import mlx.core as mx

from .engine import Engine, Token, load_model

PREFILL_CHUNK = int(os.environ.get("PREFILL_CHUNK", "256"))
MAX_BATCH = int(os.environ.get("MAX_BATCH", "32"))


@dataclass
class Request:
    prompt: list[int]
    max_tokens: int
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    done_prefill: int = 0
    cache: list = field(default_factory=list)
    generated: list[int] = field(default_factory=list)
    sent: str = ""
    last: int = 0
    arrived: float = field(default_factory=time.perf_counter)


class ChunkedPrefillEngine(Engine):
    name = "chunked-prefill"

    def __init__(self, model=None, tokenizer=None):
        from mlx_lm.models.cache import make_prompt_cache
        if model is None:
            model, tokenizer = load_model()
        self.model, self.tok = model, tokenizer
        self._make_cache = lambda: make_prompt_cache(model)
        self.eos = set(getattr(tokenizer, "eos_token_ids", None) or {tokenizer.eos_token_id})
        self.inbox: queue.Queue = queue.Queue()
        self.waiting: deque[Request] = deque()
        self.active: list[Request] = []
        self.batch_cache: list | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- streaming helpers -------------------------------------------------------------------------------
    def _emit(self, r: Request, token: int) -> bool:
        """Stream one token; returns True if the request is finished."""
        if token in self.eos:
            return True
        r.generated.append(token)
        text = self.tok.decode(r.generated)
        if len(text) > len(r.sent) and not text.endswith("�"):  # only whole characters
            r.loop.call_soon_threadsafe(r.out.put_nowait, Token(text[len(r.sent):]))
            r.sent = text
        return len(r.generated) >= r.max_tokens

    def _finish(self, r: Request) -> None:
        r.loop.call_soon_threadsafe(r.out.put_nowait, None)

    # ---- the scheduler -----------------------------------------------------------------------------------
    def _admit(self) -> None:
        block = not self.active and not self.waiting  # idle: sleep until work arrives
        try:
            while True:
                self.waiting.append(self.inbox.get(block=block))
                block = False
        except queue.Empty:
            pass

    def _prefill_step(self) -> None:
        if not self.waiting or len(self.active) >= MAX_BATCH:
            return
        r = self.waiting[0]
        if not r.cache:
            r.cache = self._make_cache()
        chunk = r.prompt[r.done_prefill:r.done_prefill + PREFILL_CHUNK]
        logits = self.model(mx.array([chunk]), cache=r.cache)
        r.done_prefill += len(chunk)
        if r.done_prefill < len(r.prompt):
            mx.eval([c.state for c in r.cache])
            return  # more of this prompt next iteration; decode keeps running meanwhile
        first = int(mx.argmax(logits[0, -1]).item())
        self.waiting.popleft()
        if self._emit(r, first):
            self._finish(r)
            return
        r.last = first
        from mlx_lm.models.cache import BatchKVCache
        single = [BatchKVCache.merge([c]) for c in r.cache]
        if self.batch_cache is None:
            self.batch_cache = single
        else:
            for big, one in zip(self.batch_cache, single):
                big.extend(one)
        r.cache = []  # now lives in the batch cache
        self.active.append(r)

    def _decode_step(self) -> None:
        if not self.active:
            return
        x = mx.array([[r.last] for r in self.active])
        logits = self.model(x, cache=self.batch_cache)
        toks = mx.argmax(logits[:, -1, :], axis=-1).tolist()
        keep = []
        for i, (r, t) in enumerate(zip(self.active, toks)):
            if self._emit(r, int(t)):
                self._finish(r)
            else:
                r.last = int(t)
                keep.append(i)
        if len(keep) < len(self.active):
            self.active = [self.active[i] for i in keep]
            if keep:
                for c in self.batch_cache:
                    c.filter(keep)  # free finished requests' KV memory now
            else:
                self.batch_cache = None

    def _loop(self) -> None:
        while True:
            self._admit()
            self._prefill_step()
            self._decode_step()

    async def generate(self, prompt: str, max_tokens: int) -> AsyncIterator[Token]:
        q: asyncio.Queue[Token | None] = asyncio.Queue()
        self.inbox.put(Request(self.tok.encode(prompt), max_tokens, asyncio.get_running_loop(), q))
        while (tok := await q.get()) is not None:
            yield tok
        yield Token("", done=True)

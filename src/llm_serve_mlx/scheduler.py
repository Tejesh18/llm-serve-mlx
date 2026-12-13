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

Performance: decode is pipelined like mlx-lm's generate loop. The next step's forward pass is queued on the GPU
(mx.async_eval) before Python reads and streams the current step's tokens, so the GPU never waits on Python. Text is
built with each request's own streaming detokenizer, so a token costs the same at position 500 as at position 5.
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
    generated: int = 0
    detok: object = None
    streamed_first: bool = False  # its first token was streamed at prefill; the pipeline must not emit it again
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
        self.pending = None  # tokens of the step in flight (lazy mx.array, one per active request)
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- streaming helpers -------------------------------------------------------------------------------
    def _emit(self, r: Request, token: int) -> bool:
        """Stream one token; returns True if the request is finished."""
        if token in self.eos:
            return True
        r.generated += 1
        r.detok.add_token(token)
        seg = r.detok.last_segment
        if seg:
            r.loop.call_soon_threadsafe(r.out.put_nowait, Token(seg))
        return r.generated >= r.max_tokens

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
        if r.detok is None:
            r.detok = self.tok.detokenizer  # a fresh streaming detokenizer per request
        if r.done_prefill < len(r.prompt):
            mx.eval([c.state for c in r.cache])
            return  # more of this prompt next iteration; decode keeps running meanwhile
        first = int(mx.argmax(logits[0, -1]).item())
        self.waiting.popleft()
        if self._emit(r, first):
            self._finish(r)
            return
        from mlx_lm.models.cache import BatchKVCache
        single = [BatchKVCache.merge([c]) for c in r.cache]
        if self.batch_cache is None:
            self.batch_cache = single
        else:
            for big, one in zip(self.batch_cache, single):
                big.extend(one)
        r.cache = []  # now lives in the batch cache
        r.streamed_first = True
        self.active.append(r)
        nxt = mx.array([first])  # its next decode input joins the step in flight, in the same row order as the cache
        self.pending = nxt if self.pending is None else mx.concatenate([self.pending, nxt])

    def _decode_step(self) -> None:
        if not self.active:
            return
        # queue the next forward pass on the GPU first, using the (still lazy) tokens of the step in flight
        logits = self.model(self.pending[:, None], cache=self.batch_cache)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.async_eval(nxt)
        # meanwhile, stream the tokens of the step that just finished
        keep = []
        for i, (r, t) in enumerate(zip(self.active, self.pending.tolist())):
            if r.streamed_first:  # this row's token is the first token, already streamed at prefill
                r.streamed_first = False
                keep.append(i)
                continue
            if self._emit(r, int(t)):
                self._finish(r)
            else:
                keep.append(i)
        if len(keep) == len(self.active):
            self.pending = nxt
            return
        self.active = [self.active[i] for i in keep]
        if not keep:
            self.batch_cache, self.pending = None, None
            return
        for c in self.batch_cache:
            c.filter(keep)  # free finished requests' KV memory now
        self.pending = nxt[mx.array(keep)]  # their extra speculative token is simply dropped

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

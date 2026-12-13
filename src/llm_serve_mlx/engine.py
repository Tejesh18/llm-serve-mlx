"""Inference engines behind the server. Each turns a prompt into a stream of tokens.

    NaiveEngine   one request at a time (a lock around mlx-lm's stream_generate): the baseline every
                  later engine is measured against. Simple, and terrible under concurrency: request N waits
                  for requests 1..N-1 to finish completely.

    MLXBatchEngine  the reference: mlx-lm's BatchGenerator (continuous batching) driven by one background loop
                  that admits new requests between decode steps and streams each token to its own client.

Later stages add an engine with its own scheduler and a paged KV-cache manager, measured against both.
"""
from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass

MODEL_ID = os.environ.get("MODEL", "mlx-community/Qwen3-8B-4bit")


@dataclass
class Token:
    text: str
    done: bool = False


class Engine:
    name = "base"

    async def generate(self, prompt: str, max_tokens: int) -> AsyncIterator[Token]:  # pragma: no cover
        raise NotImplementedError
        yield


def load_model():
    from mlx_lm import load
    return load(MODEL_ID)


class NaiveEngine(Engine):
    """Baseline: requests run strictly one after another."""
    name = "naive"

    def __init__(self, model=None, tokenizer=None):
        if model is None:
            model, tokenizer = load_model()
        self.model, self.tok = model, tokenizer
        self._lock = asyncio.Lock()

    async def generate(self, prompt: str, max_tokens: int) -> AsyncIterator[Token]:
        from mlx_lm import stream_generate
        async with self._lock:  # one request owns the model at a time
            loop = asyncio.get_running_loop()
            q: asyncio.Queue[Token | None] = asyncio.Queue()

            def run() -> None:  # MLX work happens off the event loop
                for resp in stream_generate(self.model, self.tok, prompt, max_tokens=max_tokens):
                    loop.call_soon_threadsafe(q.put_nowait, Token(resp.text))
                loop.call_soon_threadsafe(q.put_nowait, None)

            threading.Thread(target=run, daemon=True).start()
            while (tok := await q.get()) is not None:
                yield tok
            yield Token("", done=True)


class MLXBatchEngine(Engine):
    """Reference continuous batching: new requests join the running batch at the next decode step."""
    name = "mlx-batch"

    def __init__(self, model=None, tokenizer=None, max_batch: int = 32):
        import queue
        from mlx_lm.generate import BatchGenerator
        if model is None:
            model, tokenizer = load_model()
        self.model, self.tok = model, tokenizer
        eos = sorted(getattr(tokenizer, "eos_token_ids", None) or {tokenizer.eos_token_id})
        self.gen = BatchGenerator(model, stop_tokens=[[t] for t in eos], completion_batch_size=max_batch,
                                  prefill_batch_size=min(8, max_batch))
        self.inbox: queue.Queue = queue.Queue()
        self.live: dict[int, tuple] = {}  # uid -> (event loop, asyncio queue, token ids so far, text sent so far)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        import queue
        while True:
            block = not self.live  # idle: wait for work instead of spinning
            try:
                while True:
                    prompt, max_tokens, loop, q = self.inbox.get(block=block)
                    block = False
                    (uid,) = self.gen.insert([self.tok.encode(prompt)], max_tokens=[max_tokens])
                    self.live[uid] = (loop, q, [], "")
            except queue.Empty:
                pass
            _, responses = self.gen.next()
            for r in responses:
                loop, q, ids, sent = self.live[r.uid]
                if r.finish_reason != "stop":
                    ids.append(r.token)
                    text = self.tok.decode(ids)
                    if len(text) > len(sent) and not text.endswith("\ufffd"):  # whole characters only
                        loop.call_soon_threadsafe(q.put_nowait, Token(text[len(sent):]))
                        sent = text
                    self.live[r.uid] = (loop, q, ids, sent)
                if r.finish_reason is not None:
                    loop.call_soon_threadsafe(q.put_nowait, None)
                    del self.live[r.uid]

    async def generate(self, prompt: str, max_tokens: int) -> AsyncIterator[Token]:
        q: asyncio.Queue[Token | None] = asyncio.Queue()
        self.inbox.put((prompt, max_tokens, asyncio.get_running_loop(), q))
        while (tok := await q.get()) is not None:
            yield tok
        yield Token("", done=True)


ENGINES = {"naive": NaiveEngine, "mlx-batch": MLXBatchEngine}


def _chunked(*a, **k):  # imported lazily: scheduler.py imports this module
    from .scheduler import ChunkedPrefillEngine
    return ChunkedPrefillEngine(*a, **k)


ENGINES["chunked-prefill"] = _chunked

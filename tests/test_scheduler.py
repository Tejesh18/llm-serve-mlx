"""Correctness of my scheduler against the naive engine. (Loads the local model: RUN_MODEL_TESTS=1.)

- Alone, a request must produce exactly the naive engine's greedy text: same math, same order.
- Batched, outputs may legitimately drift after a while: padded batched matmuls round differently and can flip a
  near-tied argmax. mlx-lm's own BatchGenerator drifts on the same prompt, so the batched check compares openings.
"""
import asyncio
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 (loads the model)")
# "Name three prime numbers." is left out on purpose: after "Also, name" the model scores " the" and " three"
# exactly equal (28.875 each), so any engine may break that tie either way.
PROMPTS = ["What is a hash map?", "Explain TCP in one sentence.", "Describe how DNS works."]


async def _collect(engine, prompt, n):
    return "".join([t.text async for t in engine.generate(prompt, n)]).strip()


def test_scheduler_matches_naive():
    from llm_serve_mlx.engine import NaiveEngine, load_model
    from llm_serve_mlx.scheduler import ChunkedPrefillEngine
    model, tok = load_model()

    async def run():
        naive, sched = NaiveEngine(model, tok), ChunkedPrefillEngine(model, tok)
        ref = [await _collect(naive, p, 24) for p in PROMPTS]
        alone = [await _collect(sched, p, 24) for p in PROMPTS]
        together = await asyncio.gather(*(_collect(sched, p, 24) for p in PROMPTS))
        return ref, alone, together

    ref, alone, together = asyncio.run(run())
    assert alone == ref
    for a, b in zip(ref, together):
        assert a.split()[:6] == b.split()[:6]

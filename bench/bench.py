"""Load test: N concurrent streaming requests, measured the way serving systems are judged.

    uv run python bench/bench.py --concurrency 1 8 16 --requests 32 --max-tokens 128

Per run: throughput (generated tokens/s across all requests), time to first token (TTFT, p50/p99),
end-to-end latency (p50/p99). Results are appended to bench/results.jsonl so engines can be compared.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

PROMPTS = [
    "Explain how a hash map handles collisions.",
    "Summarize the causes of the 2008 financial crisis in three sentences.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What is the difference between a process and a thread?",
    "Describe how TCP establishes a connection.",
    "Give three tips for writing clear technical documentation.",
    "Explain what an index is in a relational database.",
    "What does a load balancer do?",
]


LONG_DOC = ("The quarterly report covers revenue, margins, segment performance, guidance, risks and capital returns. " * 120)


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def one(client: httpx.AsyncClient, url: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    ttft, n = None, 0
    async with client.stream("POST", url, json={"prompt": prompt, "max_tokens": max_tokens}) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            if ttft is None:
                ttft = time.perf_counter() - t0
            n += 1
    return {"ttft": ttft or 0.0, "latency": time.perf_counter() - t0, "tokens": n}


async def run(base: str, concurrency: int, total: int, max_tokens: int, long_every: int = 0) -> dict:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=None) as client:
        engine = (await client.get(f"{base}/health")).json()["engine"]

        async def task(i: int):
            async with sem:
                prompt = PROMPTS[i % len(PROMPTS)]
                if long_every and i % long_every == 0:  # mixed workload: some users send a long document
                    prompt = LONG_DOC + "\nSummarize the report above in one sentence."
                r = await one(client, f"{base}/v1/completions", prompt, max_tokens)
                r["long"] = bool(long_every and i % long_every == 0)
                return r

        t0 = time.perf_counter()
        rows = await asyncio.gather(*(task(i) for i in range(total)))
        wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in rows)
    short = [r for r in rows if not r.get("long")] or rows
    return {"engine": engine, "concurrency": concurrency, "requests": total, "max_tokens": max_tokens,
            "throughput_tok_s": round(toks / wall, 1), "wall_s": round(wall, 1),
            "ttft_p50_s": round(pct([r["ttft"] for r in rows], 50), 3), "ttft_p99_s": round(pct([r["ttft"] for r in rows], 99), 3),
            "latency_p50_s": round(pct([r["latency"] for r in rows], 50), 2),
            "latency_p99_s": round(pct([r["latency"] for r in rows], 99), 2),
            "mean_tokens": round(statistics.mean(r["tokens"] for r in rows), 1), "long_every": long_every,
            "short_ttft_p50_s": round(pct([r["ttft"] for r in short], 50), 3),
            "short_ttft_p99_s": round(pct([r["ttft"] for r in short], 99), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--long-every", type=int, default=0, help="every Nth request sends a ~2,000-token document")
    a = ap.parse_args()
    out = Path(__file__).parent / "results.jsonl"
    for c in a.concurrency:
        res = asyncio.run(run(a.url, c, a.requests, a.max_tokens, a.long_every))
        print(json.dumps(res))
        with out.open("a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()

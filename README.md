# llm-serve-mlx

An LLM inference server for Apple Silicon, built up in measured stages: a naive baseline, continuous batching, and a
scheduler tuned for time-to-first-token under load. Every stage is benchmarked with the same load test.

## Why I built it

My [filing-agent](https://github.com/Tejesh18/filing-agent) runs on a local model on my Mac, and running its 25-question
eval took more than ten minutes because the model served one request at a time. That made me curious how production
systems like vLLM serve many users at once, so I built a server and measured each technique as I added it.

## Results (Qwen3-8B-4bit, Apple M5, 128 tokens per request)

| Engine | Concurrent users | Throughput (tok/s) | Time to first token p50 | Latency p50 |
|---|---|---|---|---|
| naive (one request at a time) | 1 | 25.8 | 0.12 s | 4.9 s |
| naive (one request at a time) | 8 | 24.8 | 35.8 s | 40.8 s |
| mlx-batch (continuous batching, reference) | 1 | 25.7 | 0.14 s | 4.9 s |
| mlx-batch (continuous batching, reference) | 8 | **118.7** | **0.74 s** | 8.8 s |
| mlx-batch (continuous batching, reference) | 16 | **185.5** | 1.28 s | 10.9 s |

At 8 users the naive server's throughput doesn't move: requests wait in line, and the 8th waits 36 s for its first
token. Continuous batching (new requests join the running batch between decode steps) gives **4.8x the throughput at
8 users and 7.2x at 16**, and cuts time to first token at 8 users from 35.8 s to 0.74 s. The cost: each request's own
latency rises (4.9 s to 8.8 s) because it now shares every decode step. Next: my own scheduler, aimed at tail TTFT.

## Run it

```bash
uv sync
ENGINE=naive uv run uvicorn llm_serve_mlx.server:app --port 8000     # or ENGINE=mlx-batch
uv run python bench/bench.py --concurrency 1 8 16 --requests 16 --max-tokens 128
```

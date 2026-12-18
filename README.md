# llm-serve-mlx

[![tests](https://github.com/Tejesh18/llm-serve-mlx/actions/workflows/tests.yml/badge.svg)](https://github.com/Tejesh18/llm-serve-mlx/actions/workflows/tests.yml)
![mixed-load TTFT](https://img.shields.io/badge/short--request_TTFT_under_mixed_load-12x_lower-2ea44f)
![throughput](https://img.shields.io/badge/mixed--load_throughput-2.2x-2ea44f)
![license](https://img.shields.io/badge/license-MIT-blue)

An LLM inference server for Apple Silicon with **my own continuous-batching scheduler with chunked prefill**, built
from mlx-lm's model and KV-cache primitives, and benchmarked against a naive server and mlx-lm's own batching engine.

## Why I built it

My [filing-agent](https://github.com/Tejesh18/filing-agent) runs on a local model on my Mac, and its 25-question eval
took more than ten minutes because the model served one request at a time. That made me curious how production
systems like vLLM serve many users at once, so I built a server and measured each technique as I added it.

## Results

Qwen3-8B-4bit on an Apple M5 (AC power), 128 generated tokens per request, all three engines run back-to-back on the
same load. *Mixed load* = 16 concurrent users where every 4th request sends a ~2,000-token document.

| Workload | Metric | naive | mlx-lm BatchGenerator | **mine (chunked prefill)** |
|---|---|---|---|---|
| Mixed | throughput | 20.8 tok/s | 24.2 tok/s | **54.1 tok/s** |
| Mixed | short requests' time to first token, p50 | 87.9 s | 74.1 s | **6.0 s** |
| Mixed | short requests' time to first token, p99 | 100.5 s | 76.0 s | **23.4 s** |
| Mixed | end-to-end latency p50 / p99 | 92 / 106 s | 88 / 126 s | **37 / 56 s** |
| Uniform, 8 users | throughput | 27.5 tok/s | **125.5 tok/s** | 116.0 tok/s |
| Uniform, 8 users | time to first token p50 / p99 | 32.7 / 32.7 s | 0.63 / **0.69 s** | **0.23** / 1.11 s |
| Uniform, 16 users | throughput | 27.6 tok/s | **211.4 tok/s** | 180.7 tok/s |
| 1 user | throughput | **27.6 tok/s** | 24.9 tok/s | 24.3 tok/s |

What the numbers say:
- **Continuous batching is the big win over naive serving**: 4.6x (mlx-lm) to 4.2x (mine) the throughput at 8 users,
  and time to first token drops from ~33 s to under a second.
- **Chunked prefill wins under mixed load.** When some users send long documents, mlx-lm prefills up to 8 prompts
  together in 2,048-token steps, so short requests queue behind long ones. Mine processes at most 256 prompt tokens per
  loop and interleaves them with decode steps, so short requests get their first token **12x sooner (p50)** and
  **3.2x sooner (p99)**, with **2.2x the throughput**.
- **mlx-lm wins on uniform short prompts** (8-17% more throughput, tighter tail TTFT), because it prefills several
  prompts in one batched pass while mine prefills one prompt at a time. Batched prefill of several short prompts per
  step is the obvious next change.

Correctness: a request run alone through my scheduler produces exactly the naive engine's greedy output; batched
outputs match on their openings (padded batched matmuls round slightly differently, and mlx-lm's own engine shows the
same drift). One test prompt is excluded because the model scores two next tokens exactly equal (28.875 each).

## How it works

```mermaid
flowchart LR
    C([clients]) -- SSE streams --> S[FastAPI server]
    S --> I[(inbox)]
    I --> L{scheduler loop}
    L -- "prefill ≤256 tokens<br/>of the oldest waiting prompt" --> P[per-request KV cache]
    P -- "prompt done: stream first token,<br/>merge cache into the batch" --> B[batched KV cache]
    L -- "one decode step for every<br/>running request (pipelined)" --> B
    B -- "finished: filter rows,<br/>free memory" --> L
```

- **`scheduler.py`** (mine): the loop above. Decode is pipelined: the next forward pass is queued on the GPU
  (`mx.async_eval`) before Python streams the current step's tokens. Each request has its own streaming detokenizer.
- **`engine.py`**: the naive baseline and a thin driver around mlx-lm's `BatchGenerator` used as the reference.
- **`bench/bench.py`**: async load generator measuring throughput, time to first token and latency percentiles, with
  an optional mixed workload of long documents.

## OpenAI-style chat with tool calling

`POST /v1/chat/completions` takes OpenAI-style `messages` and `tools`, renders them with the model's own chat template,
and parses Qwen3's `<tool_call>` output back into OpenAI `tool_calls`, so agents and OpenAI clients can run on this
server. My [local-agent](https://github.com/Tejesh18/local-agent) uses it.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is in notes/?"}],
  "tools": [{"type": "function", "function": {"name": "list_dir", "description": "List a folder",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]}'
```

## Run it

Install it (Apple Silicon, Python 3.12+) and start the server:

```bash
pip install llm-serve-mlx          # or: uv tool install llm-serve-mlx
llm-serve-mlx --model mlx-community/Qwen3-8B-4bit --port 8000
```

`--engine` picks the scheduler: `chunked-prefill` (default), `mlx-batch` or `naive`.

From a clone, to run the benchmarks and tests:

```bash
uv sync
ENGINE=chunked-prefill uv run uvicorn llm_serve_mlx.server:app --port 8000   # or naive, mlx-batch
uv run python bench/bench.py --concurrency 1 8 16 --requests 16 --max-tokens 128
uv run python bench/bench.py --concurrency 16 --requests 32 --long-every 4   # mixed workload
RUN_MODEL_TESTS=1 uv run pytest                                               # includes the model correctness test
```

Benchmark on AC power with Low Power Mode off: on battery the GPU runs at about half speed.

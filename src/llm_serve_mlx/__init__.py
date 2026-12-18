"""llm-serve-mlx: an LLM inference server for Apple Silicon."""

import argparse
import os


def main() -> None:
    """`llm-serve-mlx` command: start the OpenAI-style server."""
    ap = argparse.ArgumentParser(prog="llm-serve-mlx", description=__doc__)
    ap.add_argument("--engine", default="chunked-prefill", choices=["chunked-prefill", "mlx-batch", "naive"],
                    help="scheduler to serve with (default: chunked-prefill)")
    ap.add_argument("--model", default=os.environ.get("MODEL", "mlx-community/Qwen3-8B-4bit"),
                    help="MLX model path or Hugging Face id (default: mlx-community/Qwen3-8B-4bit)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    # the server reads these when it is imported, so set them first
    os.environ["ENGINE"] = args.engine
    os.environ["MODEL"] = args.model
    import uvicorn

    uvicorn.run("llm_serve_mlx.server:app", host=args.host, port=args.port)

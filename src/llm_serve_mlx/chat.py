"""OpenAI-style chat on top of the raw completion engines: render messages (and tool definitions) with the model's own
chat template, then turn the model's text back into an assistant message.

Qwen3 writes a tool call as <tool_call>{"name": ..., "arguments": {...}}</tool_call>; those become OpenAI `tool_calls`,
and the rest of the text becomes `content`. A <think>...</think> block, if the model emits one, is dropped.
"""
from __future__ import annotations

import json
import re
import uuid

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _normalize(m: dict) -> dict:
    """OpenAI clients send content=None on tool-call turns and arguments as a JSON string; chat templates (Qwen3's)
    expect a content string and arguments as a dict."""
    m = {**m, "content": m.get("content") or ""}
    if m.get("tool_calls"):
        calls = []
        for c in m["tool_calls"]:
            f = dict(c.get("function", c))
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"] or "{}")
                except json.JSONDecodeError:
                    pass
            calls.append({**c, "function": f})
        m["tool_calls"] = calls
    return m


def render(tokenizer, messages: list[dict], tools: list[dict] | None = None) -> str:
    """The prompt string for these messages, ending where the assistant's reply starts."""
    messages = [_normalize(m) for m in messages]
    kwargs = {"tools": tools} if tools else {}
    try:  # Qwen3: answer directly; an agent loop wants actions, not long hidden reasoning
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False, **kwargs)
    except TypeError:  # templates that don't take enable_thinking
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)


def parse(text: str) -> dict:
    """Model output -> OpenAI assistant message ({role, content, tool_calls?})."""
    text = _THINK.sub("", text)
    calls = []
    for m in _TOOL_CALL.finditer(text):
        try:
            call = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue  # leave malformed calls in the content so the caller can see what the model wrote
        args = call.get("arguments", {})
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": call.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args)}})
    content = _TOOL_CALL.sub("", text).strip() if calls else text.strip()
    msg: dict = {"role": "assistant", "content": content or None}
    if calls:
        msg["tool_calls"] = calls
    return msg

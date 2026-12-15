import json

from llm_serve_mlx.chat import _normalize, parse


def test_normalize_openai_tool_turn_for_templates():
    m = _normalize({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]})
    assert m["content"] == "" and m["tool_calls"][0]["function"]["arguments"] == {"a": 1}


def test_plain_answer():
    assert parse("Paris.") == {"role": "assistant", "content": "Paris."}


def test_tool_call_becomes_openai_tool_calls():
    msg = parse('Let me check.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>')
    assert msg["content"] == "Let me check."
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "a.txt"}


def test_two_calls_and_think_block_dropped():
    text = ('<think>plan</think><tool_call>{"name": "a", "arguments": {}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>')
    msg = parse(text)
    assert [c["function"]["name"] for c in msg["tool_calls"]] == ["a", "b"]
    assert msg["content"] is None


def test_malformed_call_stays_visible():
    msg = parse("<tool_call>{not json}</tool_call>")
    assert "tool_calls" not in msg and "not json" in msg["content"]

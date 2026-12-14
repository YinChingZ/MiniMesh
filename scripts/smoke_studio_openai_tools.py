"""Run two real external tool loops and print the OpenAI and resident cache evidence."""
import argparse
import os
import json
import re
import urllib.request

MODEL = "moe-35b-adaptive"
TOOLS = [
    {"type": "function", "function": {"name": "get_stock_quote", "description": "Read a test stock quote.",
     "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert a monetary amount.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "currency": {"type": "string"}},
                    "required": ["amount", "currency"]}}},
]


def complete(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json"})
    if token := os.environ.get("MINIMESH_API_KEY"):
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=300) as res:
        if not body["stream"]:
            data = json.load(res)
            choice, = data["choices"]
            return choice["message"], choice["finish_reason"], data["usage"], data["minimesh"]

        calls, content = {}, []
        finish = usage = stats = None
        for line in res:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                delta = choice["delta"]
                if delta.get("content"):
                    content.append(delta["content"])
                for part in delta.get("tool_calls", []):
                    call = calls.setdefault(part["index"], dict(function={"arguments": ""}))
                    for key in ("id", "type"):
                        if key in part:
                            call[key] = part[key]
                    fn = part.get("function", {})
                    if "name" in fn:
                        call["function"]["name"] = fn["name"]
                    call["function"]["arguments"] += fn.get("arguments", "")
                if choice["finish_reason"]:
                    finish, stats = choice["finish_reason"], chunk["minimesh"]
        else:
            raise RuntimeError("stream ended before [DONE]")
        message = dict(role="assistant", content="".join(content) or None)
        if calls:
            message["tool_calls"] = [calls[i] for i in range(len(calls))]
        if not (finish and stats and usage):
            raise RuntimeError("missing final choice or usage chunk")
        return message, finish, usage, stats


def run(url, stream):
    symbol = "MESH"
    price = "137.42" if stream else "218.73"
    observation = {"symbol": symbol, "price": price, "currency": "USD"}
    body = dict(model=MODEL, tools=TOOLS, max_tokens=160, stream=stream, messages=[
        dict(role="system", content="Use the external quote exactly once. Then answer from the observation."),
        dict(role="user", content=[dict(type="text", text=f"What is the test price of {symbol} in USD?")])])
    if stream:
        body["stream_options"] = {"include_usage": True}
    # Exercise both auto detection and the SDK's named choice followed by auto.
    if not stream:
        body["tool_choice"] = {"type": "function", "function": {"name": "get_stock_quote"}}

    def turn():
        message, finish, usage, stats = complete(url, body)
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert cached == stats["cached_tokens"], stats
        assert cached + stats["prefilled_tokens"] == usage["prompt_tokens"], stats
        return dict(message=message, finish_reason=finish, usage=usage, **{
            k: stats[k] for k in ("cache_status", "cached_tokens", "prefilled_tokens", "ttft_ms")})

    first = turn()
    assert first["finish_reason"] == "tool_calls", first
    call, = first["message"]["tool_calls"]
    assert call["type"] == "function" and re.fullmatch(r"call_[0-9a-f]+", call["id"]), call
    assert call["function"]["name"] == "get_stock_quote", first
    assert json.loads(call["function"]["arguments"]) == {"symbol": symbol}, first
    body["messages"].extend([first["message"], dict(role="tool", tool_call_id=call["id"],
        name="get_stock_quote", content=json.dumps(observation))])
    body["tool_choice"] = "auto"
    second = turn()
    assert second["finish_reason"] == "stop" and price in second["message"]["content"], second
    assert second["cache_status"] == "tail_hit" and second["cached_tokens"] > first["usage"]["prompt_tokens"], second
    return dict(stream=stream, observation=observation, turn1=first, turn2=second)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default=os.environ.get("MINIMESH_STUDIO_URL", "http://127.0.0.1:8080").rstrip("/") + "/v1/chat/completions")
    args = cli.parse_args()
    print(json.dumps([run(args.url, stream) for stream in (False, True)], indent=2, ensure_ascii=False))

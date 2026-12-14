import json
import uuid
import re

import pytest

from minimesh.studio.engine import RawAssistant
from minimesh.studio.openai_tools import ToolCallParser, normalize_message
from tests.test_studio_api import api, chat

ROUTE = "/v1/chat/completions"
TOOLS = [dict(type="function", function=dict(name="lookup", description="Look up a key", parameters={
    "type": "object", "properties": {"key": {"type": "string"}, "filters": {"type": "object"},
                                      "count": {"type": "integer"}}})),
         dict(type="function", function=dict(name="ping", parameters={"type": "object"}))]
NAMED = {"type": "function", "function": {"name": "lookup"}}
NATIVE = ('<tool_call>\n<function=lookup>\n<parameter=key>\n001\n</parameter>\n'
          '<parameter=filters>\n{"b":2, "a":1}\n</parameter>\n<parameter=count>\n3\n</parameter>\n'
          '</function>\n</tool_call>')
LEGACY = '<tool_call>{ "name":"ping",  "arguments":{} }</tool_call>'


def generated(engine, chunks):
    invocations = []
    def generate(history, limit, k, phase, agent, emit, *, tools=None):
        invocations.append((history, tools, agent))
        for i, piece in enumerate(chunks):
            emit(piece, {"token_id": 700 + i})
        return dict(prompt_tokens=120, cached_tokens=80, prefilled_tokens=40,
                    completion_tokens=len(chunks), finish_reason="stop")
    engine.group.generate = generate
    return invocations


def frames(response):
    with response:
        assert response.status == 200
        records = response.read().decode().strip().split("\n\n")
    assert records[-1] == "data: [DONE]"
    return [json.loads(r.removeprefix("data: ")) for r in records[:-1]]


def test_incremental_prose_has_only_the_minimum_possible_tag_delay():
    p = ToolCallParser(TOOLS)
    assert list(p.feed("ready <")) == [{"content": "ready "}]
    assert list(p.feed("tool_")) == []
    assert list(p.feed("cast")) == [{"content": "<tool_cast"}]
    assert list(p.feed("x<tool_call")) == [{"content": "x"}]
    assert list(p.feed(">")) == []
    assert list(p.feed('{"name":"ping","arguments":{}}</tool_')) == []
    delta, prose = p.feed("call>done!")
    assert delta["tool_calls"][0]["index"] == 0 and prose == {"content": "done!"}
    assert list(p.feed(" <t")) == [{"content": " "}]
    assert list(p.finish("stop")) == [{"content": "<t"}]


@pytest.mark.parametrize("wire", [NATIVE, LEGACY])
def test_every_two_chunk_boundary_and_single_character_chunks(wire):
    for pieces in [[wire[:i], wire[i:]] for i in range(len(wire) + 1)] + [list(wire)]:
        p = ToolCallParser(TOOLS)
        deltas = [d for piece in pieces for d in p.feed(piece)] + list(p.finish("stop"))
        assert len(deltas) == 1
        call, = deltas[0]["tool_calls"]
        assert re.fullmatch(r"call_[0-9a-f]+", call["id"])
        assert call["type"] == "function" and call["index"] == 0
        if wire == NATIVE:
            assert json.loads(call["function"]["arguments"]) == {"key": "001", "filters": {"b": 2, "a": 1}, "count": 3}
        else:
            assert call["function"] == {"name": "ping", "arguments": "{}"}


@pytest.mark.parametrize("wire", [
    NATIVE.replace("001", "line 1\n </tool_call> <&\nline 3"),
    '<tool_call>{"name":"lookup","arguments":{"key":"line 1\\n </tool_call> <&\\nline 3"}}</tool_call>',
])
def test_literal_delimiter_in_function_argument(wire):
    p = ToolCallParser(TOOLS)
    deltas = [d for c in wire for d in p.feed(c)]
    assert len(deltas) == 1 and json.loads(p.calls[0]["function"]["arguments"])["key"] == "line 1\n </tool_call> <&\nline 3"


@pytest.mark.parametrize("stream", [False, True])
def test_gateway_external_single_turn_multiple_calls_with_usage(api, stream):
    engine, request = api
    calls = generated(engine, ["Working. <", "tool_", NATIVE[len("<tool_"):], LEGACY, " Done."])
    body = chat(tools=TOOLS, stream=stream, stream_options={"include_usage": True},
                minimesh={"agent_mode": True})
    response = request(ROUTE, body, headers={"Authorization": "Bearer " + uuid.uuid4().hex})
    if stream:
        chunks = frames(response)
        usage = chunks[-1]["usage"]
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert all("usage" not in c for c in chunks[:-1])
        deltas = [c["choices"][0]["delta"] for c in chunks[:-1]]
        assert deltas[0] == {"role": "assistant"}
        assert "".join(d.get("content", "") for d in deltas) == "Working.  Done."
        structured = [tc for d in deltas for tc in d.get("tool_calls", [])]
        assert [tc["index"] for tc in structured] == [0, 1]
    else:
        assert response.status == 200
        data = json.load(response)
        choice, = data["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] == "Working.  Done."
        structured = choice["message"]["tool_calls"]
        assert all("index" not in tc for tc in structured)
        usage = data["usage"]
    assert usage == dict(prompt_tokens=120, completion_tokens=5, total_tokens=125, prompt_tokens_details={"cached_tokens":80})
    assert [tc["function"]["name"] for tc in structured] == ["lookup", "ping"]
    assert len({tc["id"] for tc in structured}) == 2
    assert calls == [(body["messages"], TOOLS, False)]


@pytest.mark.parametrize("wire", [
    '<tool_call>{"name":"lookup","arguments":BAD}</tool_call>',
    '<tool_call>{"name":"lookup","arguments":',
    NATIVE.replace('{"b":2, "a":1}', '{"b": }'),
    '<tool_call><function=unknown></function></tool_call>',
])
@pytest.mark.parametrize("stream", [False, True])
def test_malformed_calls_come_back_as_plain_text(api, wire, stream):
    engine, request = api
    generated(engine, list(wire))
    res = request(ROUTE, chat(tools=TOOLS, stream=stream))
    if stream:
        chunks = frames(res)
        assert all("usage" not in c for c in chunks)
        choices = [c["choices"][0] for c in chunks]
        assert "".join(c["delta"].get("content", "") for c in choices) == wire
        assert choices[-1]["finish_reason"] == "stop"
    else:
        choice, = json.load(res)["choices"]
        assert choice["message"] == {"role": "assistant", "content": wire}
        assert choice["finish_reason"] == "stop"


@pytest.mark.parametrize("name,named,accepted", [("lookup", None, True), ("unknown", None, False),
                                                 ("lookup", "lookup", True), ("lookup", "ping", False)])
def test_bare_name_stream_repair_obeys_active_choice(name, named, accepted):
    wire = '<tool_call>{"' + name + '","arguments":{"key":"literal </tool_call> text"}}</tool_call>'
    parser = ToolCallParser(TOOLS, named=named)
    deltas = [d for piece in wire for d in parser.feed(piece)] + list(parser.finish("stop"))
    if accepted:
        assert len(deltas) == 1 and parser.calls[0]["function"] == {
            "name": name, "arguments": '{"key":"literal </tool_call> text"}'}
    else:
        assert not parser.calls and parser.malformed
        assert "".join(d["content"] for d in deltas) == wire


def test_eos_can_terminate_a_complete_call_but_length_cannot():
    wire = LEGACY.removesuffix("</tool_call>")
    for reason, field in [("stop", "tool_calls"), ("length", "content")]:
        p = ToolCallParser(TOOLS)
        assert list(p.feed(wire)) == []
        final, = p.finish(reason)
        assert field in final
        if field == "content":
            assert final[field] == wire


@pytest.mark.parametrize("choice", ["auto", "required", NAMED])
def test_echo_uses_raw_ids_and_normalizes_tool_messages(api, choice):
    engine, request = api
    invite = [{"role": "system", "content": "Brief."}, {"role": "user", "content": [
        {"type": "text", "text": "Look "}, {"type": "text", "text": "up."}]}]
    calls = generated(engine, [NATIVE, ""])
    body = {**chat(tools=TOOLS, tool_choice=choice), "messages": invite}
    first = json.load(request(ROUTE, body))["choices"][0]
    assert first["message"]["content"] is None
    call, = first["message"]["tool_calls"]
    assert calls[0][0][-1]["content"] == "Look up."
    if choice != "auto":
        assert "must call" in calls[0][0][0]["content"]
        if choice == NAMED:
            assert "lookup" in calls[0][0][0]["content"]
    call["function"]["arguments"] = json.dumps(json.loads(call["function"]["arguments"]), sort_keys=True, indent=2)
    history = [*invite, first["message"], dict(role="tool", name="lookup", tool_call_id=call["id"],
                                              content=[{"type": "text", "text": "42"}])]
    def reply(messages):
        res = request(ROUTE, {**body, "messages": messages, "tool_choice": "auto"})
        assert res.status == 200
        res.read()
    reply(history)
    replay = calls[-1][0]
    assert isinstance(replay[-2], RawAssistant) and replay[-2].token_ids == [700, 701]
    assert replay[-2]["content"] == NATIVE
    assert replay[-1] == dict(role="tool", name="lookup", tool_call_id=call["id"], content="42")
    # Stale/edited histories must go through the normal template mapping.
    reply([*history[:1], dict(role="user", content="Edited"), *history[2:]])
    assistant = calls[-1][0][-2]
    assert not isinstance(assistant, RawAssistant)
    assert assistant["tool_calls"][0]["function"]["arguments"]["key"] == "001"


def test_none_with_web_agent_flag_is_a_plain_turn(api):
    engine, request = api
    calls = generated(engine, ["A plain answer"])
    data = json.load(request(ROUTE, chat(tools=TOOLS, tool_choice="none", minimesh={"agent_mode":True})))
    assert data["choices"][0]["message"] == dict(role="assistant", content="A plain answer")
    (history, tools, agent), = calls
    assert tools is None and not agent and "without calling" in history[0]["content"]


@pytest.mark.parametrize("extra", [
    {"tools": {}}, {"tools": [{"type":"custom"}]}, {"tools": [TOOLS[0], TOOLS[0]]},
    {"tool_choice": "required"}, {"tool_choice": "sometimes", "tools": TOOLS},
    {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "missing"}}},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]},
    {"messages": [{"role": "assistant", "tool_calls": [{"type":"function","id":"x","function":{
        "name":"ping","arguments":"[]"}}]}]},
])
def test_invalid_request_is_rejected_before_generation(api, extra):
    engine, request = api
    assert request(ROUTE, {**chat(), **extra}).status == 400
    assert not engine.group.calls


@pytest.mark.parametrize("choice,reply", [("required", "Only prose."), (NAMED, LEGACY)])
def test_choice_violation_does_not_return_a_successful_completion(api, choice, reply):
    engine, request = api
    generated(engine, [reply])
    # The test double has no resident KV state.
    engine.group.inflight = False
    engine.group.invalidate = lambda: None
    res = request(ROUTE, chat(tools=TOOLS, tool_choice=choice))
    assert res.status == 422 and "requested function" in json.load(res)["error"]["message"]
    chunks = frames(request(ROUTE, chat(tools=TOOLS, tool_choice=choice, stream=True)))
    assert chunks[-1]["error"]["type"] == "tool_choice_error"
    assert all(not c.get("choices", [{}])[0].get("finish_reason") for c in chunks)
    assert engine.state == "ready"


def test_message_input_is_not_mutated():
    item = dict(role="assistant", content=None, tool_calls=[dict(type="function", id="x",
                function=dict(name="ping", arguments="{}"))])
    assert normalize_message(item)["tool_calls"][0]["function"]["arguments"] == {}
    assert item["content"] is None and item["tool_calls"][0]["function"]["arguments"] == "{}"


def test_malformed_deeply_nested_argument_falls_back_without_aborting_generation():
    wire = '<tool_call>{"name":"ping","arguments":{"v":' + '[' * 1500 + 'invalid' + ']' * 1500 + '}}</tool_call>'
    p = ToolCallParser(TOOLS)
    assert list(p.feed(wire)) == [{"content": wire}]
    assert p.malformed and not p.calls


def test_literal_parameter_end_in_native_text():
    wire = NATIVE.replace("001", 'The marker is "</parameter>".')
    p = ToolCallParser(TOOLS)
    delta, = p.feed(wire)
    assert json.loads(delta["tool_calls"][0]["function"]["arguments"])["key"] == 'The marker is "</parameter>".'

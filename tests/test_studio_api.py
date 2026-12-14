import http.client
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from minimesh.studio.engine import Busy, RankGroup, Supervisor
from minimesh.studio.presets import DEFAULT, FLEET, PRESETS
from minimesh.studio.server import Gateway

TP = "dense-27b-q8-tp-spec"


class TestGroup:
    __test__ = False

    def __init__(self, name, fleet):
        self.name, self.session = name, uuid.uuid4().hex
        self.pids = {r["alias"]:i+1 for i,r in enumerate(fleet["nodes"])}
        self.release_bytes = {}
        self.calls = []
        self.first, self.resume = threading.Event(), threading.Event()
        self.resume.set()
        self.closed = False

    def start(self):
        pass

    def prompt_ids(self, messages):
        return range(sum(len(m["content"]) for m in messages))

    def generate(self, messages, limit, k, phase, agent, emit):
        self.calls.append((messages,k,phase))
        meta = dict(draft_step=1,round_ms=4,accepted_count=1,draft_k=k,round_tps=25,
                    ttft_ms=23,running_tps=21,source="draft_accepted",token_id=1)
        emit("Hi",meta)
        self.first.set()
        assert self.resume.wait(3)
        emit("!",{**meta,"source":"target_bonus","token_id":2})
        return dict(finish_reason="stop",prompt_tokens=10,completion_tokens=2,ttft_ms=23,running_tps=21)

    def close(self):
        self.closed = True


def wait(engine, state="ready"):
    deadline = time.monotonic()+4
    while time.monotonic()<deadline:
        if engine.status()["state"] == state:
            return
        time.sleep(.01)
    pytest.fail(engine.status())


@pytest.fixture
def api():
    engine = Supervisor(factory=TestGroup,monitor=False)
    engine.switch(DEFAULT)
    wait(engine)
    server = Gateway(("127.0.0.1",0),engine)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval":.02})
    thread.start()
    def request(path, body=None, headers=None):
        c = http.client.HTTPConnection(*server.server_address,timeout=3)
        if body is None:
            c.request("GET",path)
        else:
            c.request("POST",path,json.dumps(body),{"Content-Type":"application/json", **(headers or {})})
        return c.getresponse()
    try:
        yield engine,request
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        engine.close()


def chat(**extra):
    return dict(model=DEFAULT,messages=[dict(role="system",content="brief"),dict(role="user",content="hi")],**extra)


def test_health_routes_and_assets(api):
    engine,request = api
    assert {o["id"] for o in json.load(request("/v1/models"))["data"]} == set(PRESETS)
    assert json.load(request("/api/telemetry"))["active"] == DEFAULT
    status = json.load(request("/api/presets"))
    assert status["state"] == "ready"
    assert "qwen4-35b-a3b" in status["presets"]
    for name, preset in status["presets"].items():
        assert preset["max_context_tokens"] == (32768 if name == "qwen4-35b-a3b" else 16384), name
    page = request("/").read()
    assert b"MiniMesh Studio" in page and b'value="1536" min="1" max="4096"' in page
    for asset in ("/render.js","/studio.js","/studio.css"):
        assert request(asset).status == 200
    assert request("/../../AGENTS.md").status == 404


def test_stream_before_generation_finishes(api):
    engine,request = api
    group = engine.group
    group.resume.clear()
    with request("/v1/chat/completions",chat(stream=True,minimesh={"include_provenance":True},
                                              stream_options={"include_usage":True})) as response:
        assert response.status==200 and response.getheader("Content-Type")=="text/event-stream"
        def frame():
            line = response.readline().decode()
            assert line.startswith("data: ") and response.readline()==b"\n"
            return json.loads(line[6:])
        first, token = frame(), frame()
        assert first["choices"][0]["delta"] == {"role":"assistant"}
        assert first["id"] == token["id"] and token["object"]=="chat.completion.chunk"
        assert token["minimesh"]["source"]=="draft_accepted" and token["choices"][0]["delta"]["content"]=="Hi"
        group.resume.set()
        assert frame()["minimesh"]["source"]=="target_bonus"
        assert frame()["choices"][0]["finish_reason"]=="stop"
        assert frame()["usage"]["total_tokens"]==12 and response.read().strip()==b"data: [DONE]"


def test_nonstream_and_history(api):
    engine, request = api
    body = chat()
    body["messages"] += [dict(role="assistant",content="previous"),dict(role="tool",content="42"),
                         dict(role="user",content="continue")]
    data=json.load(request("/v1/chat/completions",body))
    assert data["choices"][0]["message"]==dict(role="assistant",content="Hi!")
    assert data["usage"]["completion_tokens"]==2
    assert engine.group.calls[-1][0]==body["messages"]
    assert "tokens" not in data["minimesh"]


@pytest.mark.parametrize("change", [
    dict(temperature=.1),dict(max_tokens=-1),dict(messages=[]),dict(model="missing"),
    dict(minimesh={"spec_k":True}),dict(minimesh={"keepwarm_phase":"decode_only"}),
    dict(minimesh={"spec_k":6}),dict(minimesh={"agent_mode":"yes"}),
])
def test_bad_request_does_not_disturb_resident_workers(api,change):
    engine, request = api
    session=engine.group.session
    assert request("/v1/chat/completions",{**chat(),**change}).status==400
    assert session==engine.group.session and not engine.group.calls


@pytest.fixture
def admission_api(api, monkeypatch):
    """Exercise the real gateway, tokenizer admission and rank dispatch without GPU work."""
    engine, request = api
    group = RankGroup(DEFAULT, engine.fleet)
    dispatched = []
    decoder = SimpleNamespace(reset=lambda:None, add_token=lambda token:None, last_segment="a",
                              finalize=lambda:setattr(decoder, "last_segment", ""))
    group.tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs:range(len(messages[-1]["content"]) + 2),
        detokenizer=decoder, eos_token_ids=[0])
    group.tool_end = [2]
    group.broadcast = lambda kind, **kwargs:dispatched.append(kwargs)
    def collect(kind, receive, timeout):
        receive(dict(tokens=[(1,"target_direct")], draft_k=0, accepted_count=0,
                     round_ms=1, elapsed_ms=1, stopped=False))
        offset = dispatched[-1]["offset"] + len(dispatched[-1]["prompt"])
        return [dict(offset=offset, consumed_ids=[]) for _ in group.rows]
    group.collect = collect
    monkeypatch.setattr(engine, "group", group)
    return request, dispatched


@pytest.mark.parametrize("limits,input_tokens,effective", [
    ({}, 100, 1024),
    ({"max_tokens":1}, 16320, 1),
    ({"max_tokens":4096}, 12288, 4096),
    ({"max_completion_tokens":4096}, 12289, 4095),
    ({"max_tokens":100, "max_completion_tokens":1}, 200, 1),
    ({"max_tokens":4096}, 16320, 64),
])
def test_context_admission_and_wire_budget(admission_api, limits, input_tokens, effective):
    request, dispatched = admission_api
    body = chat(**limits)
    body["messages"][-1]["content"] = "x" * (input_tokens-2)
    with request("/v1/chat/completions", body) as res:
        assert res.status == 200
        data = json.load(res)
    assert dispatched[0]["limit"] == effective and len(dispatched[0]["prompt"]) == input_tokens
    m = data["minimesh"]
    assert (m["input_tokens"], m["effective_max_tokens"], m["max_context_tokens"]) == (input_tokens, effective, 16384)
    assert m["context_used_tokens"] == input_tokens + data["usage"]["completion_tokens"]
    assert (m["cache_status"], m["cached_tokens"], m["prefilled_tokens"]) == ("miss", 0, input_tokens)
    assert data["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}


@pytest.mark.parametrize("input_tokens", [16321, 16384, 16385])
@pytest.mark.parametrize("stream", [True, False])
def test_less_than_64_remaining_returns_http_400(admission_api, input_tokens, stream):
    request, dispatched = admission_api
    body = chat(max_tokens=1, stream=stream)
    body["messages"][-1]["content"] = "x" * (input_tokens-2)
    with request("/v1/chat/completions", body) as res:
        assert res.status == 400 and "start a new chat" in json.load(res)["error"]["message"].lower()
    assert not dispatched


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("bad", [0, 4097, 1.5, True])
def test_output_range_is_enforced(admission_api, field, bad):
    request, dispatched = admission_api
    with request("/v1/chat/completions", chat(**{field:bad})) as res:
        assert res.status == 400 and "4096" in json.load(res)["error"]["message"]
    assert not dispatched


@pytest.mark.parametrize("provenance", [True, False])
def test_stream_exposes_effective_context_without_usage_opt_in(admission_api, provenance):
    request, dispatched = admission_api
    body = chat(max_tokens=4096, stream=True, minimesh={"include_provenance":provenance})
    body["messages"][-1]["content"] = "x" * 16318
    with request("/v1/chat/completions", body) as res:
        assert res.status == 200
        frames = res.read().decode().strip().split("\n\n")
    assert frames[-1] == "data: [DONE]" and dispatched[0]["limit"] == 64
    for frame in frames[1:-1]:
        m = json.loads(frame.removeprefix("data: "))["minimesh"]
        assert (m["input_tokens"], m["effective_max_tokens"], m["max_context_tokens"]) == (16320, 64, 16384)
        assert (m["cache_status"], m["cached_tokens"], m["prefilled_tokens"]) == ("miss", 0, 16320)


def test_switch_lifecycle_and_live_controls(api):
    engine, request = api
    old=engine.group
    with engine.conversation(DEFAULT):
        assert request("/api/presets/switch",dict(preset=TP)).status==202
        assert engine.state=="loading" and not old.closed
        assert request("/api/presets/switch",dict(preset=DEFAULT)).status==409
    wait(engine)
    assert old.closed and engine.active==TP
    group=engine.group
    for k,phase in ((4,"decode_only"),(5,"off"),(0,"decode_only")):
        res=request("/v1/chat/completions",{**chat(),"model":TP,"minimesh":{"spec_k":k,"keepwarm_phase":phase}})
        assert res.status==200 and json.load(res)["model"]==TP
        assert group.calls[-1][1:]==(k,phase) and engine.group is group
    assert request("/v1/chat/completions",chat()).status==409


def test_switch_fails_closed_on_unverified_release():
    engine=Supervisor(factory=TestGroup,monitor=False)
    engine.switch(DEFAULT)
    wait(engine)
    old=engine.group
    def refused():
        raise RuntimeError("old rank still present")
    old.close=refused
    engine.switch(TP)
    wait(engine,"error")
    assert engine.group is old and "still present" in engine.error
    with pytest.raises(Busy), engine.conversation(DEFAULT):
        pass


def test_telemetry_stream(api):
    _,request=api
    with request("/api/telemetry/stream") as res:
        assert res.getheader("Content-Type")=="text/event-stream"
        line=res.readline()
        assert len(json.loads(line[6:])["topology"])==7


def test_two_clients_serialize(api):
    engine, request=api
    g=engine.group
    g.resume.clear()
    def complete():
        return json.load(request("/v1/chat/completions",chat()))["choices"][0]["message"]
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(complete)
        assert g.first.wait(1)
        b=pool.submit(complete)
        time.sleep(.03)
        assert len(g.calls)==1
        g.resume.set()
        assert a.result()==b.result() and len(g.calls)==2


def test_agent_streams_tool_steps_before_answer(api):
    engine, request = api
    seen = []
    def generate(messages, limit, k, phase, agent, emit):
        seen.append(messages[-1].copy())
        text = ('<tool_call>{"name":"inspect_cluster","arguments":{}}</tool_call>'
                if len(seen)==1 else "Seven nodes.")
        for part in (text[:4], text[4:]):
            emit(part, {"source":"target_direct"})
        return dict(finish_reason="stop", prompt_tokens=20, completion_tokens=2, ttft_ms=3)
    engine.group.generate = generate
    with request("/v1/chat/completions",chat(stream=True,minimesh={"agent_mode":"on"})) as res:
        frames = res.read().decode().strip().split("\n\n")
    steps = [json.loads(f.split("data: ")[1]) for f in frames if f.startswith("event: agent_step")]
    assert [s["kind"] for s in steps] == ["tool_call","tool_result"]
    assert steps[1]["result"]["active"] == DEFAULT and seen[1]["role"] == "tool" and seen[-1]["role"] == "user"
    chunks = [json.loads(f[6:]) for f in frames[:-1] if f.startswith("data: ")]
    assert "".join(c["choices"][0]["delta"].get("content","") for c in chunks) == "Seven nodes."


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("writer_cached", [0, 1410])
def test_agent_reports_writer_telemetry_and_whole_turn_usage(api, stream, writer_cached):
    engine, request = api
    phases = iter([
        ('<tool_call>{"name":"inspect_cluster","arguments":{}}</tool_call>', 1200, 1100, 18, 800),
        ("READY", 1450, 1200, 2, 500),
        ("查好了。", 1475, writer_cached, 20, 112),
    ])
    def generate(messages, limit, k, phase, agent, emit):
        text, prompt, cached, completion, ttft = next(phases)
        emit(text, {})
        return dict(finish_reason="stop", prompt_tokens=prompt, cached_tokens=cached,
                    prefilled_tokens=prompt-cached, completion_tokens=completion,
                    context_used_tokens=prompt+completion, cache_status="tail_hit" if cached else "miss",
                    ttft_ms=ttft)

    engine.group.generate = generate
    with request("/v1/chat/completions", chat(stream=stream, minimesh={"agent_mode":True},
                                              stream_options={"include_usage":True})) as res:
        if stream:
            chunks = [json.loads(line[6:]) for line in res.read().decode().splitlines()
                      if line.startswith("data: {")]
            metrics = next(c["minimesh"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"])
            usage = next(c["usage"] for c in chunks if c.get("usage"))
        else:
            reply = json.load(res)
            metrics, usage = reply["minimesh"], reply["usage"]
    writer = metrics["model_steps"][-1]
    assert writer["phase"] == "writer" and len(metrics["model_steps"]) == 3
    assert metrics["cache_status"] == writer["cache_status"] == ("tail_hit" if writer_cached else "miss")
    assert metrics["cached_tokens"] == writer_cached and metrics["ttft_ms"] == writer["ttft_ms"] == 112
    assert metrics["cached_tokens"] + metrics["prefilled_tokens"] == metrics["prompt_tokens"] == 1475
    assert metrics["prompt_tokens"] + metrics["completion_tokens"] == metrics["context_used_tokens"] == 1495
    assert usage == dict(prompt_tokens=4125, completion_tokens=40, total_tokens=4165,
                         prompt_tokens_details={"cached_tokens":2300+writer_cached})

import base64
import json
import sys
import time
from types import SimpleNamespace

import pytest

from minimesh.studio import agent


def test_tool_call_protocol():
    assert agent.parse_call(' <tool_call>{"name":"inspect_cluster","arguments":{}}</tool_call>') == ("inspect_cluster", {})
    assert agent.parse_call("The answer is 42.") is None


@pytest.mark.parametrize("text", [
    '<tool_call>{"name":"inspect_cluster","arguments":{"code":"bad"}}</tool_call>',
    '<tool_call>{"name":"shell","arguments":{}}</tool_call>',
    '<tool_call>{"name":"run_python","arguments":{"code":4}}</tool_call>',
    '<tool_call>{',
    'prefix <tool_call>{}</tool_call>',
    '<tool_call>{}</tool_call><tool_call>{}</tool_call>',
])
def test_invalid_tool_rejected(text):
    with pytest.raises(ValueError):
        agent.parse_call(text)


@pytest.fixture
def local_docs(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in agent.DOCS:
        (docs / name).write_text("# Measurements\nDVFS changes the GPU clock.\n")
    monkeypatch.setattr(agent, "ROOT", tmp_path)
    return docs


def test_search_quotes_exact_local_lines(local_docs):
    hits = agent.query_minimesh_docs("DVFS")["matches"]
    assert hits and agent.query_minimesh_docs("xyzzywhatever") == {"matches":[]}
    for hit in hits:
        assert hit["file"] in agent.DOCS
        line = (local_docs / hit["file"]).read_text().splitlines()[hit["line"]-1]
        assert line.startswith(hit["text"])


WIKI = "mcp__web_research__search_wikipedia"


def test_missing_name_repair_requires_active_tool_and_preserves_arguments():
    wire = '<tool_call>\n { "' + WIKI + '" , "arguments" : {"query":"维基","nested":[false,3]}}\n</tool_call>'
    assert agent.parse_call(wire, {WIKI: {}}) == (WIKI, {"query": "维基", "nested": [False, 3]})
    with pytest.raises(ValueError):
        agent.parse_call(wire)


@pytest.mark.parametrize("body", [
    '{"unknown","arguments":{}}', '{"inspect_cluster","args":{}}', '{"inspect_cluster","arguments":{bad}}',
    '{"inspect_cluster","arguments":{},"name":"run_python"}', '{"inspect_cluster","arguments":{"code":"x"}}',
    '{"inspect_cluster","arguments":{},"extra":2}', '{"inspect_cluster","arguments":[]}',
])
def test_repair_rejects_other_malformed_calls(body):
    with pytest.raises(ValueError):
        agent.parse_call(agent.BEGIN + body + agent.END)


@pytest.mark.parametrize("valid_between", [False, True])
def test_consecutive_invalid_calls_go_directly_to_plain_writer(valid_between):
    bad = '<tool_call>{bad}</tool_call>'
    wire = [bad]
    if valid_between:
        wire += ['<tool_call>{"' + WIKI + '","arguments":{"query":"Ada"}}</tool_call>', bad]
    wire.append(bad)
    plans, steps, output = [], [], []

    class Model:
        input_tokens = staticmethod(lambda _: 100)
        invalidate_cache = staticmethod(lambda: None)

        def generate(self, history, limit, k, phase, tool_stop, emit):
            if tool_stop:
                assert agent.WIKI_EXAMPLE in history[0]["content"]
                emit(wire[len(plans)], {})
                plans.append(history)
            else:
                assert agent.PROMPT not in history[0]["content"]
                assert history[-1]["content"] == agent.FINAL_PROMPT
                assert len([m for m in history if m["role"] == "tool"]) == len(wire)
                emit("Final answer.", {})
            return dict(finish_reason="stop", prompt_tokens=100, completion_tokens=4)

    bridge = SimpleNamespace(tools=lambda: {WIKI: {}}, call=lambda name, args: {"error": "offline"})
    result = agent.run_loop(Model(), [dict(role="user", content="Look up Ada.")],
                            dict(limit=32, k=3, phase="off", mcp=bridge),
                            lambda text, meta: output.append(text), steps.append)
    assert len(plans) == len(wire)
    assert [s["phase"] for s in result["model_steps"]] == ["planner"] * len(wire) + ["writer"]
    assert output == ["Final answer."]
    errors = [s for s in steps if s["kind"] == "tool_result" and s["name"] == "invalid_call"]
    assert len(errors) == 2 + valid_between
    for row in errors:
        hint = json.loads(row["observation"])["error"]
        assert hint.startswith("Invalid tool_call JSON") and '"name" and "arguments"' in hint
        example = hint[hint.index(agent.BEGIN):hint.index(agent.END) + len(agent.END)]
        assert agent.parse_call(example) == ("inspect_cluster", {})


def test_inspect_uses_live_supervisor_values():
    t = dict(active="unit",session="x", topology={"a":"Draft"},keepwarm_phase="off",links=[],
             nodes={"a":{"available_bytes":42,"gpu_w":1.5}},last_request={"running_tps":2.5})
    result = agent.inspect_cluster(SimpleNamespace(telemetry=lambda:t))
    assert result["nodes"]["a"]["gpu_w"] == 1.5
    assert result["last_request"] == t["last_request"]


darwin = pytest.mark.skipif(sys.platform != "darwin",reason="Darwin kernel sandbox integration")


@darwin
def test_python_stdout_stderr_and_svg():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12"><circle cx="5" cy="5" r="2"/></svg>'
    result = agent.run_python(f'import math,sys;print(math.isqrt(1764));print("ok",file=sys.stderr);open("output.svg","w").write({svg!r})')
    assert result["stdout"] == "42\n" and result["stderr"] == "ok\n" and result["returncode"] == 0
    assert base64.b64decode(result["image"].split(",",1)[1]).decode() == svg


@darwin
def test_real_python_eight_second_deadline():
    start = time.monotonic()
    result = agent.run_python('import time;print("start",flush=True);time.sleep(60)')
    assert result["timed_out"] and result["stdout"] == "start\n"
    assert 7.8 <= time.monotonic()-start < 10


@darwin
def test_sandbox_denies_network_process_and_external_files(tmp_path):
    secret = tmp_path / "private"
    secret.write_text("private")
    programs = [f'open({str(secret)!r}).read()', f'open({str(secret)!r},"w")',
                'open("/tmp/minimesh-studio-denied-file","w")',
                'import socket;socket.socket().connect(("127.0.0.1",22))',
                'import subprocess;subprocess.run(["/usr/bin/ssh","-V"])',
                'import os;os.fork()']
    for code in programs:
        r = agent.run_python(code)
        assert r["returncode"] != 0 and "PermissionError" in r["stderr"], (code,r)
    assert secret.read_text() == "private"
    r = agent.run_python('import os;print(os.getenv("SSH_AUTH_SOCK"),os.getcwd())')
    assert r["stdout"].startswith("None /private/tmp/minimesh-tool-")


def test_plot_rejects_active_svg():
    assert not agent.safe_image(b'<svg><script>alert(1)</script></svg>')
    assert not agent.safe_image(b'<svg><image href="https://invalid"/></svg>')
    assert not agent.safe_image(b'<svg><rect fill="url(x)"/></svg>')


def test_max_five_tool_iterations_and_structured_observations(local_docs):
    seen, steps = [], []
    class Model:
        input_tokens = staticmethod(lambda history:100)

        def generate(self, history, limit, k, phase, use_agent, emit):
            seen.append([dict(m) for m in history])
            emit('<tool_call>{"name":"query_minimesh_docs","arguments":{"query":"DVFS"}}</tool_call>',{})
            return dict(finish_reason="stop",prompt_tokens=3,completion_tokens=2,ttft_ms=1)
    r = agent.run_loop(Model(),[dict(role="user",content="search")],dict(limit=40,k=3,phase="off"),
                       lambda *_:pytest.fail("tool markers leaked into assistant text"),steps.append)
    assert len(seen)==6 and sum(s["kind"]=="tool_call" for s in steps)==5
    assert seen[1][-1]["role"]=="tool" and "matches" in json.loads(seen[1][-1]["content"])
    assert r["finish_reason"]=="length" and r["completion_tokens"]==2
    assert sum(s["completion_tokens"] for s in r["model_steps"]) == 12


@darwin
def test_python_returns_png_and_limits_artifact_writes():
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jPioAAAAASUVORK5CYII="
    result = agent.run_python(f'import base64;open("output.png","wb").write(base64.b64decode({png!r}))')
    assert result["image"] == "data:image/png;base64,"+png
    r = agent.run_python('open("output.png","wb").write(b"x"*1000000)')
    assert "image" not in r


def test_tool_marker_split_after_public_preface(local_docs):
    observations, public, steps = [], [], []
    class Model:
        input_tokens = staticmethod(lambda history:100)

        def generate(self, history, limit, k, phase, use_agent, emit):
            if observations:
                tool = next(m for m in history if m["role"] == "tool")
                assert "matches" in json.loads(tool["content"])
                emit("Done.",{})
            else:
                for part in ("I will check.\n\n<to","ol_", 'call>{"name":"query_minimesh_docs",',
                             '"arguments":{"query":"DVFS"}}</tool_call>'):
                    emit(part,{})
            observations.append(True)
            return dict(finish_reason="stop",prompt_tokens=9,completion_tokens=3,ttft_ms=1)
    agent.run_loop(Model(),[dict(role="user",content="search")],dict(limit=40,k=3,phase="off"),
                   lambda s,m:public.append(s),steps.append)
    assert "".join(public)=="I will check.\n\nDone."
    assert [s["name"] for s in steps]==["query_minimesh_docs"]*2


@darwin
def test_offline_bar_plot_helper():
    r=agent.run_python('plot_bars([7,-2], ["draft","target"], width=160, height=60)')
    assert r["returncode"]==0 and r["image"].startswith("data:image/svg+xml;base64,")


@pytest.mark.parametrize("requested, tool_sizes, expected_plans", [
    (8, [150], [1024, 1024]),               # Tool alone costs more than the final answer.
    (1536, [], [1024]),                      # Direct answer can exceed the planning cap.
    (4096, [1024, 730, 294], [1024, 1024, 294]),  # Reserve 4096 out of 6144.
])
def test_agent_reserves_final_budget(monkeypatch, requested, tool_sizes, expected_plans):
    plans, finals, public, steps = [], [], [], []
    monkeypatch.setattr(agent, "run_python", lambda code:{"stdout":"42"})
    class Model:
        input_tokens = staticmethod(lambda history:200)

        def generate(self, history, limit, k, phase, use_agent, emit):
            if history[-1] == dict(role="user", content=agent.FINAL_PROMPT):
                finals.append(limit)
                count = limit
                emit("a" * limit, {})
            else:
                plans.append(limit)
                if len(plans) <= len(tool_sizes):
                    count = tool_sizes[len(plans)-1]
                    emit('<tool_call>{"name":"run_python","arguments":{"code":"print(42)"}}</tool_call>', {})
                else:
                    count = 1
                    emit("READY", {})
            assert count <= limit
            return dict(finish_reason="stop", prompt_tokens=200, completion_tokens=count, ttft_ms=1)

    result = agent.run_loop(Model(), [dict(role="user", content="answer")], dict(limit=requested, k=3, phase="off"),
                            lambda text, meta:public.append(text), steps.append)
    assert plans == expected_plans and finals == [requested]
    assert "".join(public) == "a" * requested and result["finish_reason"] == "stop"
    assert sum(s["kind"] == "tool_call" for s in steps) == len(tool_sizes)
    assert result["completion_tokens"] == requested
    total = sum(s["completion_tokens"] for s in result["model_steps"])
    assert total == requested + sum(tool_sizes) + (len(plans) > len(tool_sizes))
    assert total <= 6144


@pytest.mark.parametrize("available_chars", [6000, 247])
def test_noisy_observation_bounded_in_trace_and_final_prompt(monkeypatch, available_chars):
    steps, observed = [], []
    monkeypatch.setattr(agent, "run_python", lambda code:{"stdout":'漢"\\\n'*9000, "image":"data:big-plot"})
    class Model:
        def input_tokens(self, history):
            observation = next((m["content"] for m in reversed(history) if m["role"] == "tool"), "")
            return 16384 - 1536 - available_chars + len(observation)

        def generate(self, history, limit, k, phase, use_agent, emit):
            if tools := [m for m in history if m["role"] == "tool"]:
                observed.append(tools[-1]["content"])
                emit("done" if history[-1]["content"] == agent.FINAL_PROMPT else "READY", {})
            else:
                emit('<tool_call>{"name":"run_python","arguments":{"code":"print(42)"}}</tool_call>', {})
            return dict(finish_reason="stop", prompt_tokens=100, completion_tokens=3, ttft_ms=1)

    agent.run_loop(Model(), [dict(role="user", content="go")], dict(limit=1536, k=3, phase="off"),
                   lambda *_:None, steps.append)
    observation = steps[1]["observation"]
    assert observed == [observation, observation]
    assert len(observation) <= available_chars and json.loads(observation)["note"] == "[truncated]"
    assert "stdout" in json.loads(observation)["preview"] and "data:big-plot" not in observation
    assert "image" in steps[1]["result"]

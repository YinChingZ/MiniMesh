"""Q3 gates for validation, worker ownership and multimodal wire state."""

import base64
import io
import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimesh.core.backend import MLXBackend
from minimesh.engine.qwen4_pipeline import Qwen4Pipeline
from minimesh.runtime.launcher import _EOF
from minimesh.studio.agent import parse_call
from minimesh.studio.engine import Qwen4Group, RankGroup, Supervisor
from minimesh.studio.modalities import ThinkingStream
from minimesh.studio.openai_tools import ToolCallParser
from minimesh.studio.presets import DEFAULT, MODELS, PRESETS, QWEN4_PYTHON, V1_PYTHON
from minimesh.studio.qwen4_prompt import Qwen4Prompt, open_image
from minimesh.studio.server import options
from minimesh.transport.tcp_async import TCPTransport

QWEN4 = "qwen4-35b-a3b"


def image_part(data, kind="png"):
    return dict(type="image_url", image_url=dict(url=f"data:image/{kind};base64," +
                                                base64.b64encode(data).decode()))


@pytest.mark.parametrize("effort", [None, "off", "low", "high", "xhigh"])
def test_api_effort_and_message_order(effort):
    parts = [dict(type="text", text="Describe"), image_part(b"\x89PNG\r\n\x1a\n")]
    body = dict(model=QWEN4, messages=[dict(role="user", content=parts)])
    if effort is not None:
        body["reasoning_effort"] = effort
    _, messages, opts, *_ = options(body, DEFAULT)
    assert messages[0]["content"] == parts
    assert opts["effort"] == (effort or "high")
    with pytest.raises(ValueError, match="reasoning_effort"):
        options(dict(body, reasoning_effort="medium"), DEFAULT)
    with pytest.raises(ValueError, match="only text"):
        options(dict(body, model=DEFAULT), QWEN4)


@pytest.mark.parametrize("url", ["https://127.0.0.1/image.png", "file:///tmp/a.png",
                                "data:image/png;base64,____", "data:image/png;base64,QQ==",
                                "data:image/svg+xml;base64,PHN2Zz4="])
def test_inline_image_only(url):
    body = dict(model=QWEN4, messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url))])])
    with pytest.raises(ValueError):
        options(body, QWEN4)


def test_bound_image_decoding():
    image = pytest.importorskip("PIL.Image")
    for width, accepted in ((32, True), (1025, False)):
        buf = io.BytesIO()
        image.new("RGB", (width, width)).save(buf, format="PNG")
        part = image_part(buf.getvalue())
        if accepted:
            assert open_image(part).size == (32, 32)
        else:
            with pytest.raises(ValueError, match="image dimensions"):
                open_image(part)
    with pytest.raises(ValueError, match="invalid image"):
        open_image(image_part(b"\x89PNG\r\n\x1a\n"))


def test_thinking_stream_routes_xml_only_from_answer():
    tool = dict(type="function", function=dict(name="lookup", parameters=dict(
        type="object", properties=dict(count=dict(type="integer")))))
    thinking, parser = ThinkingStream("xhigh"), ToolCallParser([tool])
    frames = ["inspect <tool_call>example", "</tool_call></th", "ink>Answ", "er<tool_",
              "call>\n<function=lookup>\n<parameter=count>\n7\n</parameter>\n</function>\n", "</tool_call>"]
    reasoning, content, calls = [], [], []
    for frame in frames:
        for channel, text in thinking.feed(frame):
            if channel == "reasoning_content":
                reasoning.append(text)
            else:
                for delta in parser.feed(text):
                    content.append(delta.get("content", ""))
                    calls.extend(delta.get("tool_calls", []))
    assert "".join(reasoning) == "inspect <tool_call>example</tool_call>"
    assert "".join(content) == "Answer"
    assert json.loads(calls[0]["function"]["arguments"]) == {"count": 7}
    assert list(ThinkingStream("off").feed("a normal response")) == [("content", "a normal response")]
    truncated = ThinkingStream("high")
    assert list(truncated.feed("unfinished</thi")) == [("reasoning_content", "unfinished")]
    assert truncated.finish() == "</thi"


def test_mcp_can_accept_a_complete_qwen4_call_at_eos():
    partial = '<tool_call>{"name":"inspect_cluster","arguments":{}}'
    assert parse_call(partial, implicit_end=True) == ("inspect_cluster", {})
    with pytest.raises(ValueError, match="incomplete"):
        parse_call(partial)
    with pytest.raises(ValueError):
        parse_call(partial[:-1], implicit_end=True)


def test_preset_factory_and_runtime():
    engine = Supervisor(monitor=False, qwen4_plane="gige")
    old = engine.factory(DEFAULT, engine.fleet)
    new = engine.factory(QWEN4, engine.fleet)
    assert type(old) is RankGroup
    assert isinstance(new, Qwen4Group) and new.plane == "gige"
    assert PRESETS[DEFAULT].python_bin == V1_PYTHON and PRESETS[QWEN4].python_bin == QWEN4_PYTHON


def test_released_rank_eof_does_not_discard_other_workers():
    group = RankGroup(DEFAULT, {"nodes": [dict(alias="mini01"), dict(alias="mini02")]})
    group.children = [SimpleNamespace(node=SimpleNamespace(alias=row["alias"])) for row in group.rows]
    group.events.put((1, dict(type="released", metal_bytes=1)))
    group.events.put((1, _EOF))
    group.events.put((0, dict(type="released", metal_bytes=2)))
    group.collect("released", timeout=1)
    assert group.release_bytes == {"mini01": 2, "mini02": 1}


def test_fleet_probe_checks_every_pid_and_port(monkeypatch):
    rows = [dict(alias=f"mini{i:02}") for i in range(1, 8)]
    group = RankGroup(DEFAULT, {"nodes": rows})
    group.pids = {row["alias"]: i for i, row in enumerate(rows, 1)}
    group.addresses = [[["127.0.0.1", 8000 + i]] for i in range(1, 8)]
    calls = {}

    def fake_check(args, **_):
        node, probe = args
        calls[node] = json.loads(probe)
        return json.dumps(dict(free=20 * 1024**3))

    monkeypatch.setattr("minimesh.studio.engine.command", lambda node, module, flag, data: (node["alias"], data))
    monkeypatch.setattr(subprocess, "check_output", fake_check)
    group.probe()
    assert calls == {row["alias"]: dict(ports=group.addresses[i], pid=i+1) for i, row in enumerate(rows)}


def test_pp_ring_forwards_rank_zero_mrope_on_prefill_and_decode():
    mx = pytest.importorskip("mlx.core")

    class Stage:
        backend = SimpleNamespace(peak_allocator_bytes=lambda: 0)

        def __init__(self, rank):
            self.rank, self.last = rank, rank == 2
            self.seen = []

        def fresh_state(self):
            return []

        def ple_stats(self):
            return None

        def forward(self, ids, hidden, caches, offset, *, project, positions, embeddings=None):
            self.seen.append((offset, positions))
            if self.rank == 0:
                assert embeddings == ("image-embeddings" if offset == 0 else None)
            else:
                assert hidden.shape == (1, len(ids[0]), 1)
            return mx.zeros((1, len(ids[0]), 1), dtype=mx.bfloat16)

    stages = [Stage(rank) for rank in range(3)]
    listeners = [socket.create_server(("127.0.0.1", 0)) for _ in stages]
    addresses = [listener.getsockname() for listener in listeners]
    prefill = [[[1, 2, 2, 4]], [[1, 2, 3, 4]], [[1, 3, 2, 4]]]
    decode = [[[5]]] * 3

    def run(rank):
        with TCPTransport(rank, addresses, backend=MLXBackend(), listener=listeners[rank], connect_timeout=5) as net:
            pipe = Qwen4Pipeline(stages[rank], net, lambda _: None, timeout=5)
            if rank:
                pipe.serve()
            else:
                pipe.execute(0, dict(op="forward", ids=[[8, 9, 9, 10]], positions=prefill, project=True),
                             embeddings="image-embeddings")
                pipe.execute(1, dict(op="forward", ids=[[7]], positions=decode, project=True))
                pipe.execute(2, dict(op="stop"))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, range(3)))
    assert [stage.seen for stage in stages] == [[(0, prefill), (4, decode)]] * 3


def test_native_template_efforts_and_stock_processor():
    pytest.importorskip("mlx_vlm.models.qwen4.processing_qwen4")
    directory = Path(MODELS / PRESETS[QWEN4].directory / "rank_0")
    if not directory.is_dir():
        pytest.skip("requires the pinned Repo B rank-0 artifacts")
    native = Qwen4Prompt(directory)
    rendered = {}
    for effort in ("off", "low", "high", "xhigh"):
        ids, pixels, grid = native.prepare([dict(role="user", content="hello")], effort)
        rendered[effort] = native.tokenizer.decode(ids)
        assert f"Reasoning effort is set to {effort}." in rendered[effort]
        assert rendered[effort].endswith("<think></think>" if effort == "off" else "<think>")
        assert pixels is None and grid is None
    assert len(set(rendered.values())) == 4

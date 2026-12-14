from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from minimesh.bench import workloads
from minimesh.engine.joint_draft import JointDraft
from minimesh.engine.mlxlm_bridge import NativePPCache
from minimesh.studio import agent
from minimesh.studio.engine import RankGroup, RawAssistant, Supervisor
from minimesh.studio.presets import DEFAULT
from minimesh.studio.rank import Resident


def rank_group():
    group = RankGroup(DEFAULT, {"nodes": [{} for _ in range(7)]})
    group.prompt_ids = list
    decoder = SimpleNamespace(reset=lambda: None, add_token=lambda _: None,
                              finalize=lambda: None, last_segment="")
    group.tokenizer = SimpleNamespace(detokenizer=decoder, eos_token_ids=[99])
    group.tool_end = [98]
    return group


@pytest.mark.parametrize("next_prompt,offset", [
    ([3, 4, 5, 6, 99], 4),             # exactly one unseen token (unconsumed EOS)
    ([3, 4, 5, 6, 99, 10, 11], 4),     # multiple unseen rows
    ([3, 4, 5, 6], 0),                 # identical prompt cannot supply first logits
    ([3, 4], 0), ([3, 0, 5, 6, 7], 0), # shortened or edited history
])
def test_coordinator_publishes_consumed_prefix_only_after_all_acks(next_prompt, offset):
    group = rank_group()
    requests = []
    group.broadcast = lambda kind, **msg: requests.append(msg)

    def done(kind, receive, timeout):
        assert group.inflight and not group.cached_token_ids
        msg = requests[-1]
        # Target predicted 5, 6, then EOS. Only 5 and 6 were fed back.
        receive(dict(tokens=[(5, "target_direct"), (6, "draft_accepted")], stopped=True,
                     round_ms=1, elapsed_ms=1, draft_k=2, accepted_count=1))
        n = msg["offset"] + len(msg["prompt"]) + 2
        return [dict(offset=n, consumed_ids=[5, 6])] + [dict(offset=n) for _ in range(6)]

    group.collect = done
    args = (8, 3, "off", False, lambda *_: None)
    group.generate([3, 4], *args)
    assert group.cached_token_ids == [3, 4, 5, 6]
    result = group.generate(next_prompt, *args)
    assert requests[-1]["prompt"] == next_prompt[offset:]
    assert requests[-1]["offset"] == result["cached_tokens"] == offset
    assert result["cache_status"] == ("tail_hit" if offset else "miss")
    assert result["prefilled_tokens"] == len(next_prompt) - offset


@pytest.mark.parametrize("failure", ["worker_timeout", "rank_offset", "client_abort"])
def test_failed_inflight_request_discards_the_whole_group(failure):
    supervisor = Supervisor(monitor=False)
    group = rank_group()
    supervisor.group, supervisor.active, supervisor.state = group, DEFAULT, "ready"
    group.cached_token_ids = [12]
    group.broadcast = lambda *a, **kw: None
    group.probe = lambda: None

    def done(kind, receive, timeout):
        if failure == "worker_timeout":
            raise TimeoutError("waiting for rank")
        if failure == "rank_offset":
            return [dict(offset=2, consumed_ids=[])] * 6 + [dict(offset=3)]
        receive(dict(tokens=[(7, "target_direct")], stopped=False, round_ms=1,
                     elapsed_ms=1, draft_k=0, accepted_count=0))

    def disconnected(*_):
        raise BrokenPipeError("client disconnected")

    group.collect = done
    with pytest.raises((TimeoutError, RuntimeError, BrokenPipeError)), supervisor.conversation(DEFAULT):
        supervisor.generate([12, 13], 1, 3, "off", False, disconnected)
    assert group.cached_token_ids == [] and supervisor.group is None


def test_disconnect_after_compute_resets_idle_residents_before_unlock():
    supervisor = Supervisor(monitor=False)
    group = rank_group()
    supervisor.group, supervisor.active, supervisor.state = group, DEFAULT, "ready"
    group.cached_token_ids = [12]
    commands = []
    group.broadcast = commands.append
    group.collect = lambda kind, timeout: [dict(offset=0)] * 7
    with pytest.raises(ConnectionResetError), supervisor.conversation(DEFAULT):
        raise ConnectionResetError("writing the final response")
    assert group.cached_token_ids == [] and commands == ["reset"]
    assert supervisor.group is group and not group.inflight


@pytest.mark.parametrize("stop", [2, 3, 5, 7])
def test_spec_stop_inside_verified_chain_restores_both_input_histories(stop, monkeypatch):
    cache = NativePPCache.__new__(NativePPCache)
    cache.blocks, cache.history, cache.seq_len = [], [], 3
    draft = JointDraft(SimpleNamespace(cache=cache))
    def forward(ids, *, capture):
        token, = ids
        cache.history.append([])
        cache.seq_len += 1
        return token + 1, None
    draft.forward = forward

    target_inputs = []
    class Target:
        previous = []
        def dispatch(self, step, base, keep, inputs):
            target_inputs.extend(self.previous[:keep])
            assert base == 3 + len(target_inputs)
            self.previous = inputs
            return []
        def predictions(self, step, rows):
            return [t + 1 for t in self.previous]

    monkeypatch.setattr(workloads, "_span", lambda *a, **kw: nullcontext())
    opts = SimpleNamespace(timeout=1, draft_depth=3, decode_tokens=20, confidence=None)
    emitted = [1]
    workloads._joint_tail(SimpleNamespace(rank=0), None, opts, [10, 11, 12], emitted,
                          defaultdict(int, rounds=[]), [], draft, Target(), stop_ids={stop})
    assert emitted == list(range(1, stop + 1))
    assert target_inputs == emitted[:-1]
    assert cache.seq_len == 3 + len(target_inputs) and not cache.history and not draft.inputs


def test_live_offset_checks_every_native_kv_layer_and_pending_ssr():
    cache = SimpleNamespace(seq_len=9, failed=False, history=[],
                            blocks=[(None, SimpleNamespace(offset=n), False) for n in (9, 8)])
    resident = Resident.__new__(Resident)
    resident.draft, resident.pipe = None, SimpleNamespace(cache=cache)
    with pytest.raises(RuntimeError):
        resident.offset()
    cache.blocks[1][1].offset = 9
    assert resident.offset() == 9
    cache.history.append([])
    with pytest.raises(RuntimeError):
        resident.offset()


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize=True, **kwargs):
        text = "".join("<"+m["role"]+">"+m["content"].strip()+"!" for m in messages)
        text += "<assistant>"
        return self.encode(text) if tokenize else text


def test_five_agent_calls_and_writer_append_verbatim_emissions(monkeypatch):
    group = RankGroup(DEFAULT, {"nodes": []})
    group.tokenizer = Tokenizer()
    group.input_tokens = lambda msgs: len(group.prompt_ids(msgs))
    previous = []
    records = []
    call = 'Checking.\n  <tool_call>{ "name": "run_python", "arguments": {"code":"print(7)"} }</tool_call>'
    monkeypatch.setattr(agent, "run_python", lambda code: {"stdout": "7"})
    def generate(history, limit, k, phase, use_agent, emit):
        prompt = group.prompt_ids(history)
        if previous:
            assert prompt[:len(previous)] == previous
            raw = [m for m in history if isinstance(m, RawAssistant)][-1]
            assert raw["content"] == call and raw.token_ids == [300, 301]
        # Deliberately assign a different tokenization than encode(decode(ids)).
        if len(records) < 5:
            emit(call[:12], {"token_id":300})
            emit(call[12:], {"token_id":301})
        else:
            emit("7", {"token_id":55})
        cached = len(previous) if previous else 0
        records.append(prompt)
        previous[:] = prompt + [300, 301]
        return dict(cache_status="tail_hit" if cached else "miss", cached_tokens=cached,
                    prefilled_tokens=len(prompt)-cached, prompt_tokens=len(prompt), completion_tokens=2,
                    finish_reason="stop", ttft_ms=1)
    group.generate = generate
    result = agent.run_loop(group, [dict(role="user", content="calculate")],
                            dict(limit=20, k=3, phase="off"), lambda *_: None, lambda *_: None)
    assert len(records) == 6
    assert [m["cache_status"] for m in result["model_steps"]] == ["miss"] + ["tail_hit"] * 5
    assert result["cached_tokens"] + result["prefilled_tokens"] == result["prompt_tokens"]


@pytest.mark.parametrize("failure", ["invalid_call", "tool_exception", "tool_timeout"])
def test_agent_invalidates_before_continuing_after_tool_failure(monkeypatch, failure):
    events = []
    class Model:
        input_tokens = staticmethod(lambda _: 120)
        invalidate_cache = staticmethod(lambda: events.append("reset"))
        def generate(self, history, limit, k, phase, use_agent, emit):
            call = '<tool_call>{"name":"run_python","arguments":{"code":"print(7)"}}</tool_call>'
            if failure == "invalid_call":
                call = "<tool_call>bad json</tool_call>"
            emit(call if not events else "READY", {})
            events.append("generate")
            return dict(prompt_tokens=120, completion_tokens=1, ttft_ms=1, finish_reason="stop")

    def python(code):
        if failure == "tool_exception":
            raise ValueError("tool failed")
        return {"timed_out": True}
    monkeypatch.setattr(agent, "run_python", python)
    agent.run_loop(Model(), [dict(role="user", content="calculate")], dict(limit=20, k=3, phase="off"),
                   lambda *_: None, lambda *_: None)
    assert events == ["generate", "reset", "generate", "generate"]


def test_abort_while_a_tool_is_running():
    from threading import Event
    release = Event()
    def check():
        raise ConnectionAbortedError("client left")
    try:
        with pytest.raises(ConnectionAbortedError):
            agent.read_observation(release.wait, {}, check)
    finally:
        release.set()

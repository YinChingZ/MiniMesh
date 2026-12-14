"""Serialize conversations and switches across one resident, admitted rank group."""
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict

from minimesh.runtime._release import package_fingerprint
from minimesh.runtime.launcher import _Child, _EOF, _nodes
from minimesh.transport.tcp_async import mesh_order
from .presets import CONTEXT, FLEET, MIN_HEADROOM, MODELS, PRESETS, ROOT
from .telemetry import Monitor, command

RANK = "minimesh.studio.rank"


class InvalidChat(ValueError):
    pass


class ContextFull(InvalidChat):
    pass


class Busy(RuntimeError):
    pass


class RawAssistant(dict):
    """An assistant turn whose model-chosen tokenization must survive replay."""

    def __init__(self, text, token_ids):
        super().__init__(role="assistant", content=text)
        self.token_ids = token_ids


class RankGroup:
    def __init__(self, name, fleet):
        self.name, self.fleet = name, fleet
        self.rows = fleet["nodes"]
        self.children = []
        self.cached_token_ids = []
        self.inflight = False
        self.check_client = None
        self.events = queue.Queue()
        self.addresses = [[] for _ in self.rows]
        self.pids = {}
        self.release_bytes = {}
        self.release_memory = {}
        self.release_warning = None
        self.session = uuid.uuid4().hex

    def probe(self):
        def check(pair):
            node, ports = pair
            output = subprocess.check_output(command(node, RANK, "--probe", json.dumps(dict(ports=ports, pid=self.pids.get(node["alias"])))),
                                             cwd=ROOT, timeout=15, text=True, stderr=subprocess.PIPE)
            free = json.loads(output)["free"]
            if node["alias"] == "mini06" and free < 10 * 1024**3 + 256 * 1024**2:
                raise RuntimeError("mini06 disk headroom too close to 10 GiB")
        with ThreadPoolExecutor(len(self.rows)) as pool:
            list(pool.map(check, zip(self.rows, self.addresses)))

    def collect(self, kind, on_round=None, timeout=150, ranks=None):
        pending = set(range(len(self.children))) if ranks is None else set(ranks)
        deadline = time.monotonic()+timeout
        replies = {}
        while pending:
            try:
                remaining = deadline - time.monotonic()
                if self.check_client and kind == "done":
                    self.check_client()
                    remaining = min(remaining, .25)
                i, msg = self.events.get(timeout=max(0, remaining))
            except queue.Empty:
                if time.monotonic() < deadline:
                    continue
                raise TimeoutError(f"waiting for {kind}, ranks {sorted(pending)}") from None
            child = self.children[i]
            if kind == "released" and msg is _EOF and i not in pending:
                continue
            if msg is _EOF or isinstance(msg, Exception):
                raise child.fail(f"control channel closed waiting for {kind}")
            tag = msg["type"]
            if tag == "invalid_chat" and i == 0 and kind in ("prepared", "count"):
                raise InvalidChat(msg["error"])
            if tag == "error":
                raise child.fail(msg["error"])
            if tag == "round" and i == 0 and on_round:
                on_round(msg)
                deadline = time.monotonic() + timeout
                continue
            if tag != kind or i not in pending:
                raise child.fail(f"unexpected {tag} while waiting for {kind}")
            pending.remove(i)
            replies[i] = msg
            if kind == "listening":
                self.addresses[i].append([msg["host"], msg["port"]])
                self.pids[child.node.alias] = msg["pid"]
            if kind == "ready" and msg["pair"]:
                self.addresses[i].append(msg["pair"])
            if kind == "released":
                self.release_bytes[child.node.alias] = msg["metal_bytes"]
                if "memory" in msg:
                    self.release_memory[child.node.alias] = msg["memory"]
        return [replies[i] for i in sorted(replies)]

    def broadcast(self, kind, **data):
        for child in self.children:
            child.send(kind, **data)

    def start(self):
        self.probe()
        preset = PRESETS[self.name]
        config = preset.config(self.fleet)
        nodes, _ = _nodes("cluster", len(self.rows), {r["alias"]:config["model_dir"] for r in self.rows}, FLEET)
        order = mesh_order([n.outbound_only for n in nodes])
        digest = package_fingerprint()
        for i, (node, row) in enumerate(zip(nodes, self.rows, strict=True)):
            worker = dict(row, python312_path=preset.python_bin)
            child = _Child(i, node, command(worker, RANK), dict(os.environ), self.events)
            self.children.append(child)
            child.send("start", rank=i, alias=node.alias, host=node.host, digest=digest, config=config,
                       case=preset.case, dial_order=order, one_mss_peers=node.one_mss_peers)
        listeners = self.collect("listening")
        self.broadcast("connect", endpoints=[(m["host"], m["port"]) for m in listeners],
                       profiles=[m["memory"] for m in listeners])
        if len({r["signature"] for r in self.collect("admission")}) != 1:
            raise RuntimeError("workers disagree on memory or checkpoint manifest")
        self.broadcast("load")
        self.collect("ready")
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        directory = MODELS / preset.directory
        eos = json.loads((directory / "generation_config.json").read_bytes())["eos_token_id"]
        self.tokenizer = load_tokenizer(directory, {"local_files_only": True}, eos_token_ids=eos)
        self.tool_end = self.tokenizer.encode("</tool_call>", add_special_tokens=False)
        if len(self.tool_end) != 1:
            raise ValueError("this tokenizer does not have the tool-call stop token")

    def prompt_ids(self, messages, tools=None):
        try:
            kwargs = dict(add_generation_prompt=True, enable_thinking=False, preserve_thinking=True)
            if tools:
                kwargs["tools"] = tools
            raw = [m for m in messages if isinstance(m, RawAssistant)]
            if not raw:
                return list(self.tokenizer.apply_chat_template(messages, **kwargs))
            # Template the framing, including <think> and tool wrappers. Append
            # assistant IDs verbatim, even for noncanonical BPE or whitespace.
            markers = [uuid.uuid4().hex for _ in raw]
            pending = iter(markers)
            framed = [dict(role="assistant", content=next(pending)) if isinstance(m, RawAssistant)
                      else m for m in messages]
            rendered = self.tokenizer.apply_chat_template(framed, tokenize=False, **kwargs)
            ids = []
            for marker, message in zip(markers, raw, strict=True):
                before, rendered = rendered.split(marker, 1)
                ids.extend(self.tokenizer.encode(before, add_special_tokens=False))
                ids.extend(message.token_ids)
            ids.extend(self.tokenizer.encode(rendered, add_special_tokens=False))
            return ids
        except Exception as exc:
            raise InvalidChat(f"invalid chat history: {exc}") from exc

    def generate(self, messages, limit, k, phase, agent, emit, *, tools=None):
        started = time.monotonic()
        ids = self.prompt_ids(messages, tools) if tools else self.prompt_ids(messages)
        remaining = CONTEXT - len(ids)
        if remaining < MIN_HEADROOM:
            raise ContextFull(f"{len(ids)} input tokens in a {CONTEXT}-token context. "
                              f"Start a new chat or shorten the history to leave at least {MIN_HEADROOM} tokens.")
        limit = min(limit, remaining)
        previous = self.cached_token_ids
        offset = len(previous) if len(ids) > len(previous) and ids[:len(previous)] == previous else 0
        admission = dict(input_tokens=len(ids), effective_max_tokens=limit, max_context_tokens=CONTEXT,
                         cache_status="tail_hit" if offset else "miss", cached_tokens=offset,
                         prefilled_tokens=len(ids) - offset)
        decoder = self.tokenizer.detokenizer
        decoder.reset()
        count = accepted = proposed = 0
        first_ms = ttft_ms = None
        end_reason = "length"
        last = dict(admission, context_used_tokens=len(ids))
        def receive(msg):
            nonlocal count, accepted, proposed, first_ms, ttft_ms, last, end_reason
            if first_ms is None:
                ttft_ms = (time.monotonic() - started) * 1000
            first_ms = msg["elapsed_ms"] if first_ms is None else first_ms
            count += len(msg["tokens"])
            accepted += msg["accepted_count"]
            proposed += msg["draft_k"]
            dt = msg["elapsed_ms"] - first_ms
            last = dict(**admission, context_used_tokens=len(ids)+count,
                        round_ms=msg["round_ms"], accepted_count=msg["accepted_count"], draft_k=msg["draft_k"],
                        running_tps=(count-1)*1000/dt if dt and count>1 else None, ttft_ms=ttft_ms,
                        round_tps=len(msg["tokens"])*1000/msg["round_ms"] if msg["round_ms"] else None,
                        acceptance_rate=accepted/proposed if proposed else None)
            if msg["stopped"]:
                end_reason = "stop"
            for i, (token, source) in enumerate(msg["tokens"]):
                decoder.add_token(token)
                emit(decoder.last_segment, dict(**last, token_id=token, source=source, draft_step=i+1))
        self.cached_token_ids = []
        self.inflight = True
        self.broadcast("generate", prompt=ids[offset:], offset=offset, limit=limit, k=k, phase=phase,
                       stop_ids=list(self.tokenizer.eos_token_ids), tool_end_ids=self.tool_end if agent else [])
        replies = self.collect("done", receive, timeout=300)
        consumed = ids + replies[0]["consumed_ids"]
        if len(replies) != len(self.rows) or any(r["offset"] != len(consumed) for r in replies):
            raise RuntimeError("resident KV offsets disagree with the consumed token prefix")
        self.inflight = False
        self.cached_token_ids = consumed
        decoder.finalize()
        if remainder := decoder.last_segment:
            emit(remainder, last)
        return dict(**last, prompt_tokens=len(ids), completion_tokens=count, finish_reason=end_reason)

    def invalidate(self):
        if self.cached_token_ids:
            self.cached_token_ids = []
            self.inflight = True
            self.broadcast("reset")
            if any(msg["offset"] for msg in self.collect("reset", timeout=12)):
                raise RuntimeError("resident cache reset failed")
            self.inflight = False

    def stop_workers(self):
        self.broadcast("stop")

    def close(self):
        self.cached_token_ids = []
        if not self.inflight:
            self.stop_workers()
            try:
                if self.children:
                    self.collect("released", timeout=12)
            except (TimeoutError, RuntimeError) as exc:
                self.release_warning = str(exc)
        # EOF terminates a rank even during a partial load. Verify OS ownership on
        # the actual host after SSH exit, including data-plane and TP pair ports.
        for child in self.children:
            child.outbox.put(None)
        for child in self.children:
            try:
                child.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.proc.kill()
                child.proc.wait(timeout=4)
        self.probe()


class Qwen4Group(RankGroup):
    """Keep MLX-VLM, tokenizer, vision, and PP state inside the Qwen4 ranks."""

    def __init__(self, name, fleet, plane):
        super().__init__(name, fleet)
        self.plane = plane

    def prepare(self, *, local_only=False):
        # Overlap interpreter, imports and tokenizer initialization with teardown.
        # Workers wait for "start" before taking the rank lock or loading weights.
        preset = PRESETS[self.name]
        root = str(MODELS / preset.directory)
        nodes, _ = _nodes("cluster", len(self.rows), {r["alias"]: root for r in self.rows}, FLEET, infer=False)
        for i, (node, row) in enumerate(zip(nodes, self.rows, strict=True)):
            if local_only and i:
                break
            if i < len(self.children):
                continue
            worker = dict(row, python312_path=preset.python_bin)
            argv = command(worker, RANK, "--prepare-qwen4", str(i), root)
            self.children.append(_Child(i, node, argv, dict(os.environ), self.events))

    def discard_preparation(self):
        for child in self.children:
            child.outbox.put(None)
        for child in self.children:
            try:
                child.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.proc.kill()
                child.proc.wait()

    def start(self):
        if not self.children:
            self.probe()
            self.prepare()
        preset = PRESETS[self.name]
        root = str(MODELS / preset.directory)
        digest = package_fingerprint()
        for i, child in enumerate(self.children):
            child.send("start", rank=i, alias=child.node.alias, host=child.node.host, digest=digest,
                       fleet=self.fleet, plane=self.plane, model_dir=root, case=preset.case,
                       context=preset.max_context_tokens, mtp_k=preset.spec_k)
        listeners = self.collect("listening")
        self.broadcast("connect", ports=[m["port"] for m in listeners])
        self.profiles = self.collect("ready")

    def stop_workers(self):
        if self.children:
            self.children[0].send("stop")

    def prompt_ids(self, messages):
        self.children[0].send("count", messages=messages, effort=PRESETS[self.name].reasoning_effort)
        return range(self.collect("count", ranks=(0,))[0]["tokens"])

    def generate(self, messages, limit, k, phase, agent, emit, *, tools=None, effort=None):
        started = time.monotonic()
        effort = effort or PRESETS[self.name].reasoning_effort
        self.inflight = True
        self.children[0].send("generate", messages=messages, tools=tools, effort=effort,
                              limit=limit, tool_stop=agent or bool(tools), request=uuid.uuid4().hex)
        try:
            ready, = self.collect("prepared", ranks=(0,))
        except InvalidChat:
            self.inflight = False
            raise
        count = 0
        first_ms = None
        size, offset = ready["input_tokens"], ready["cached_tokens"]
        last = dict(input_tokens=size, context_used_tokens=size, effective_max_tokens=ready["effective_max_tokens"],
                    max_context_tokens=PRESETS[self.name].max_context_tokens, active_k=ready["active_k"],
                    cached_tokens=offset, prefilled_tokens=size-offset,
                    cache_status=("prefix_hit" if ready["active_k"] else "tail_hit") if offset else "miss")

        def receive(msg):
            nonlocal first_ms, count
            count += 1
            now = (time.monotonic() - started) * 1000
            first_ms = now if first_ms is None else first_ms
            elapsed = now - first_ms
            last.update(context_used_tokens=size+count, draft_step=msg.get("draft_step", 1), ttft_ms=first_ms,
                        acceptance_rate=msg.get("acceptance_rate"),
                        running_tps=(count-1)*1000/elapsed if elapsed else None,
                        round_tps=1000*msg.get("width", 1)/msg["round_ms"] if msg["round_ms"] else None)
            emit(msg["text"], dict(last, token_id=msg["token_id"], source=msg.get("source", "target")))

        replies = self.collect("done", receive, timeout=300)
        result = replies[0]
        if any(r["offset"] != size + result["completion_tokens"] + result["discarded"] for r in replies):
            raise RuntimeError("resident Qwen4 cache offsets disagree with the consumed token prefix")
        self.inflight = False
        if result["tail"]:
            emit(result["tail"], last)
        usage = {key: result[key] for key in ("prompt_tokens", "completion_tokens", "finish_reason",
                                             "reasoning_tokens", "content_tokens", "vision_ms", "logit_file", "rope_delta")}
        return dict(last, **usage, context_used_tokens=size + result["completion_tokens"],
                    total_ms=(time.monotonic() - started) * 1000,
                    ranks={row["alias"]: reply["memory"] for row, reply in zip(self.rows, replies, strict=True)})

    def invalidate(self):
        self.inflight = True
        self.children[0].send("reset")
        if any(msg["offset"] for msg in self.collect("reset", timeout=12)):
            raise RuntimeError("resident Qwen4 cache reset failed")
        self.inflight = False


class Supervisor:
    def __init__(self, fleet=None, factory=None, monitor=True, qwen4_plane="tb4"):
        self.fleet = fleet or json.loads(FLEET.read_bytes())
        self.factory = factory or (lambda name, topology:
            Qwen4Group(name, topology, qwen4_plane) if PRESETS[name].engine_family == "qwen4"
            else RankGroup(name, topology))
        self.monitor = Monitor(self.fleet) if monitor else None
        self.gate = threading.Lock()
        self.lock = threading.RLock()
        self.group = self.active = self.target = None
        self.state, self.error, self.generating = "idle", None, False
        self.last, self.live, self.teardown = {}, {}, {}
        self.spark = deque(maxlen=64)
        self.phase = "off"
        self.closed = False
        self.prepared = None
        self.swap_baseline = {}
        if self.monitor:
            threading.Thread(target=self._watch_health, daemon=True).start()

    def _watch_health(self):
        while not self.monitor.stop.wait(1):
            sample = self.monitor.snapshot().get("mini06", {})
            free = sample.get("disk_free_bytes")
            with self.lock:
                group = self.group
                if self.state != "ready" or group is None:
                    continue
                reason = None
                if free is not None and free < 10 * 1024**3 + 256 * 1024**2:
                    reason = "mini06 is approaching its disk floor"
                elif any(c.proc.poll() is not None for c in group.children):
                    reason = "resident rank disconnected"
            if reason:
                with self.gate:
                    with self.lock:
                        if self.group is not group or self.state != "ready":
                            continue
                        self.state, self.error = "error", reason
                    try:
                        self._release()
                    except Exception as exc:
                        with self.lock:
                            self.error = f"{reason}; release verification: {exc}"

    def switch(self, name):
        if name not in PRESETS:
            raise ValueError("unknown preset")
        with self.lock:
            if self.closed or self.state == "loading":
                raise Busy("a preset transition is in progress")
            if self.state == "ready" and self.active == name:
                return
            self.target, self.state, self.error = name, "loading", None
            samples = self.monitor.snapshot() if self.monitor else {}
            self.swap_baseline = {k: v["swap_out_bytes"] for k, v in samples.items()
                                  if v.get("swap_out_bytes") is not None}
            threading.Thread(target=self._switch, args=(name,), daemon=True).start()

    def _release(self):
        if self.group:
            old = self.group
            old.close()
            with self.lock:
                self.teardown = dict(session=old.session, pids=dict(old.pids), metal_bytes=old.release_bytes,
                                     memory=getattr(old, "release_memory", {}),
                                     warning=getattr(old, "release_warning", None),
                                     ports_verified=True, pids_verified=True, when=time.time())
                self.group = self.active = None

    def _take_prepared(self, name=None):
        group, self.prepared = self.prepared, None
        if group is not None:
            if group.name == name and all(c.proc.poll() is None for c in group.children):
                return group
            group.discard_preparation()

    def _warm_tokenizer(self):
        # One owned local interpreter, no model, rank lock or network sockets.
        # The host also runs v1-only installations without Qwen4 artifacts.
        name = "qwen4-35b-a3b"
        preset = PRESETS[name]
        if (type(self.group) is RankGroup and not self.closed and
                (MODELS / preset.directory / "rank_0").is_dir() and os.access(preset.python_bin, os.X_OK)):
            group = self.factory(name, self.fleet)
            if isinstance(group, Qwen4Group):
                try:
                    group.prepare(local_only=True)
                    self.prepared = group
                except OSError:
                    group.discard_preparation()

    def _switch(self, name):
        start = time.monotonic()
        with self.gate:
            if self.closed:
                return
            try:
                prepared = self._take_prepared(name)
                if self.group is not None and PRESETS[name].engine_family == "qwen4":
                    incoming = prepared or self.factory(name, self.fleet)
                    try:
                        if isinstance(incoming, Qwen4Group):
                            incoming.prepare()
                        # close() verifies all old PIDs, ports, locks and disk floors.
                        self._release()
                    except BaseException:
                        if isinstance(incoming, Qwen4Group):
                            incoming.discard_preparation()
                        raise
                    self.group = incoming
                else:
                    self._release()
                    if prepared:
                        prepared.discard_preparation()
                    self.group = self.factory(name, self.fleet)
                start_load = time.monotonic()
                self.group.start()
                self._warm_tokenizer()
                self.profile = dict(teardown=start_load-start, ranks=getattr(self.group, "profiles", []))
                with self.lock:
                    self.active, self.phase = name, PRESETS[name].keepwarm_phase
                    self.state, self.switch_seconds = "ready", time.monotonic()-start
                    self.last, self.live = {}, {}
                    self.spark.clear()
            except Exception as exc:
                err = str(exc)
                try:
                    self._release()
                except Exception as cleanup:
                    err += f"; release verification: {cleanup}"
                with self.lock:
                    self.state, self.error = "error", err

    @contextmanager
    def conversation(self, model, check_client=None):
        with self.lock:
            if self.state == "loading":
                raise Busy("requested preset is loading")
        with self.gate:
            with self.lock:
                if self.closed or self.state != "ready" or self.active != model:
                    raise Busy("requested preset is not ready; switch it first")
                if any(c.proc.poll() is not None for c in getattr(self.group, "children", [])):
                    self.state, self.error = "error", "resident rank disconnected"
                    self._release()
                    raise Busy(self.error)
                self.generating, self.live = True, {}
            group = self.group
            group.check_client = check_client
            try:
                yield self
            except BaseException:
                if self.group is group:
                    self.invalidate_cache()
                raise
            finally:
                group.check_client = None
                with self.lock:
                    self.generating = False

    def generate(self, messages, limit, k, phase, agent, emit, *, tools=None, effort=None):
        with self.lock:
            self.phase = phase
        def token(text, meta):
            with self.lock:
                self.live = meta
                if meta.get("draft_step") == 1 and meta.get("round_tps") is not None:
                    self.spark.append(meta["round_tps"])
            emit(text, meta)
        try:
            kwargs = {"tools": tools} if tools else {}
            if effort is not None:
                kwargs["effort"] = effort
            result = self.group.generate(messages, limit, k, phase, agent, token, **kwargs)
        except InvalidChat:
            self.invalidate_cache()
            raise
        except Exception as exc:
            with self.lock:
                self.state, self.error = "error", str(exc)
            name = self.active
            self._release()
            with self.lock:
                if isinstance(exc, (ConnectionError, TimeoutError)) and self.target == name and not self.closed:
                    self.switch(name)
            raise
        return result

    def invalidate_cache(self):
        """Called under the conversation gate, including between agent steps."""
        if self.group.inflight:
            with self.lock:
                self.state, self.error = "error", "resident request interrupted"
            self._release()
            return
        try:
            self.group.invalidate()
        except Exception as exc:
            with self.lock:
                self.state, self.error = "error", str(exc)
            self._release()
            raise

    def record_completion(self, result):
        with self.lock:
            self.last = dict(result)

    @property
    def max_context_tokens(self):
        return PRESETS[self.active].max_context_tokens

    def input_tokens(self, messages):
        return len(self.group.prompt_ids(messages))

    def status(self):
        with self.lock:
            return dict(state=self.state, active=self.active, target=self.target, error=self.error,
                        profile=getattr(self, "profile", {}),
                        tokenizer_pid=self.prepared.children[0].proc.pid if self.prepared else None,
                        switch_seconds=getattr(self, "switch_seconds", None),
                        session=self.group.session if self.group else None,
                        runtime=PRESETS[self.active].python_bin if self.active else None,
                        pids=dict(self.group.pids) if self.group else {}, last_teardown=self.teardown,
                        presets={k:dict(asdict(v), system_prefix_checkpoint=bool(v.layout and v.spec_k)) for k,v in PRESETS.items()})

    def telemetry(self):
        with self.lock:
            rows = self.monitor.snapshot() if self.monitor else {}
            names = [r["alias"] for r in self.fleet["nodes"]]
            for alias, sample in rows.items():
                total = sample.get("swap_out_bytes")
                if total is not None:
                    sample["swap_delta_bytes"] = max(0, total - self.swap_baseline.setdefault(alias, total))
            delta = (sum(row["swap_delta_bytes"] for row in rows.values())
                     if len(rows) == len(names) and all("swap_delta_bytes" in row for row in rows.values()) else None)
            roles = PRESETS[self.active].roles(len(names)) if self.active else [None]*len(names)
            edges = []
            for a,b in self.fleet["links"]:
                sides = [rows.get(p["node"], {}).get("interfaces", {}).get(p["interface"]) for p in (a,b)]
                edges.append(dict(nodes=[a["node"], b["node"]], up=None if None in sides else all(sides)))
            return dict(active=self.active, state=self.state, session=self.group.session if self.group else None,
                        generating=self.generating, keepwarm_phase=self.phase,
                        topology=dict(zip(names, roles)), nodes=rows, links=edges, swap_delta_bytes=delta,
                        last_request=self.last, current=self.live if self.generating else self.last,
                        sparkline=list(self.spark))

    def close(self):
        with self.lock:
            self.closed = True
        with self.gate:
            try:
                self._take_prepared()
                self._release()
            finally:
                if self.monitor:
                    self.monitor.close()
                self.state = "idle"

"""Serialized, deadline-bounded JSON-RPC over the configured stdio servers."""
import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time

from .presets import ROOT

VERSION = "2025-06-18"
MAX_FRAME = 1024 * 1024
NAME = re.compile(r"[A-Za-z0-9_.-]{1,96}")


class RemoteError(ValueError):
    pass


class Server:
    def __init__(self, name, config, timeout):
        self.name, self.config, self.timeout = name, config, timeout
        self.lock = threading.Lock()
        self.proc = None
        self.seq = 0
        self.buffer = bytearray()
        self.tools = {}
        self.state, self.error = "connecting", None
        self.closed = False

    def send(self, obj, deadline):
        fd = self.proc.stdin.fileno()
        data = memoryview(json.dumps({"jsonrpc":"2.0", **obj}, allow_nan=False).encode() + b"\n")
        while data:
            if not select.select([], [fd], [], max(0, deadline - time.monotonic()))[1]:
                raise TimeoutError("MCP write timed out")
            data = data[os.write(fd, data):]

    def receive(self, deadline):
        fd = self.proc.stdout.fileno()
        while b"\n" not in self.buffer:
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError("MCP response timed out")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError("MCP server disconnected")
            self.buffer.extend(chunk)
            if len(self.buffer) > MAX_FRAME:
                raise ValueError("MCP response is too large")
        record, _, self.buffer = self.buffer.partition(b"\n")
        msg = json.loads(record)
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise ValueError("invalid MCP response")
        return msg

    def request(self, method, params):
        deadline = time.monotonic() + self.timeout
        self.seq += 1
        self.send(dict(id=self.seq, method=method, params=params), deadline)
        while time.monotonic() < deadline:
            msg = self.receive(deadline)
            if "method" in msg:
                if "id" in msg:
                    reply = {"result":{}} if msg["method"] == "ping" else {"error":{"code":-32601,"message":"Unsupported method"}}
                    self.send(dict(id=msg["id"], **reply), deadline)
                continue
            if msg.get("id") != self.seq:
                raise ValueError("unexpected MCP response id")
            if "error" in msg:
                raise RemoteError(str(msg["error"].get("message", "MCP request failed"))[:1000])
            if not isinstance(msg.get("result"), dict):
                raise ValueError("invalid MCP result")
            return msg["result"]
        raise TimeoutError("MCP deadline exceeded")

    def disconnect(self, reason):
        self.state, self.error, self.tools = "offline", reason, {}
        if self.proc:
            self.proc.stdin.close()
            try:
                self.proc.wait(.15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
            self.proc.stdout.close()
            self.proc = None

    def connect(self):
        with self.lock:
            if self.closed:
                return
            try:
                cmd, args = self.config["command"], self.config.get("args", [])
                if not isinstance(cmd, str) or not isinstance(args, list) or not all(isinstance(s,str) for s in args):
                    raise ValueError("expected command and argument list")
                overrides = self.config.get("env", {})
                if not isinstance(overrides, dict) or not all(
                    isinstance(k, str) and k and "=" not in k and "\0" not in k
                    and isinstance(v, str) and "\0" not in v for k, v in overrides.items()
                ):
                    raise ValueError("env must map environment variable names to strings")
                env = {**os.environ, **overrides, "PYTHONDONTWRITEBYTECODE": "1"}
                self.proc = subprocess.Popen([sys.executable if cmd == "{python}" else cmd, *args], cwd=ROOT,
                    env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    bufsize=0, start_new_session=True)
                os.set_blocking(self.proc.stdin.fileno(), False)
                hello = self.request("initialize", dict(protocolVersion=VERSION, capabilities={},
                                                        clientInfo={"name":"MiniMesh Studio","version":"1"}))
                if hello.get("protocolVersion") not in (VERSION, "2024-11-05", "2025-03-26") or "tools" not in hello.get("capabilities", {}):
                    raise ValueError("unsupported MCP version or missing tools capability")
                self.send({"method":"notifications/initialized"}, time.monotonic()+self.timeout)
                found, params, cursors = {}, {}, set()
                while not self.closed:
                    page = self.request("tools/list", params)
                    for t in page["tools"]:
                        n, schema = t["name"], t["inputSchema"]
                        if NAME.fullmatch(n) and isinstance(schema, dict):
                            found[n] = {"description":str(t.get("description",""))[:600], "inputSchema":schema}
                    cursor = page.get("nextCursor")
                    if not cursor:
                        break
                    if cursor in cursors or len(cursors) >= 32:
                        raise ValueError("invalid MCP tool pagination")
                    cursors.add(cursor)
                    params = {"cursor":cursor}
                self.tools, self.state = found, "ready"
            except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
                self.disconnect(str(exc))

    def call(self, name, args):
        with self.lock:
            if self.state != "ready" or name not in self.tools:
                raise ValueError("MCP tool unavailable")
            try:
                result = self.request("tools/call", {"name":name,"arguments":args})
                content = "\n".join(c["text"] for c in result.get("content", [])
                                    if c.get("type") == "text" and isinstance(c.get("text"), str))
                if not content and "structuredContent" in result:
                    content = json.dumps(result["structuredContent"], ensure_ascii=False)
                # Machine-readable documents must survive the bridge intact. The
                # wire frame bounds their size; the agent and UI bound their previews.
                if len(content) > 5500:
                    try:
                        structured = isinstance(json.loads(content), (dict, list))
                    except (ValueError, RecursionError):
                        structured = False
                    if not structured:
                        content = content[:5480] + "\n[truncated]"
                return {"error" if result.get("isError") else "text":content}
            except RemoteError as exc:
                return {"error":str(exc)}
            except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
                self.disconnect(str(exc))
                return {"error":str(exc)}

    def snapshot(self):
        proc = self.proc
        if self.state == "ready" and proc and proc.poll() is not None:
            with self.lock:
                if self.proc is proc:
                    self.disconnect("MCP server exited")
        return dict(state=self.state, error=self.error, tools=self.tools)

    def close(self):
        self.closed = True
        with self.lock:
            self.disconnect("Studio closed")


class Bridge:
    def __init__(self, config=None, *, timeout=12):
        self.servers = {}
        self.error = None
        try:
            definitions = json.loads(config.read_text())["servers"] if config else {}
            for name, row in definitions.items():
                if not NAME.fullmatch(name) or "__" in name:
                    continue
                server = self.servers[name] = Server(name, row, timeout)
                if not isinstance(row, dict):
                    server.state, server.error = "offline", "invalid server definition"
                elif row.get("enabled", True):
                    threading.Thread(target=server.connect, daemon=True).start()
                else:
                    server.state = "disabled"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.error = str(exc)

    def status(self):
        return {"servers":{k:s.snapshot() for k,s in self.servers.items()}, "error":self.error}

    def tools(self):
        return {f"mcp__{server}__{name}":spec for server, row in self.status()["servers"].items()
                if row["state"] == "ready" for name, spec in sorted(row["tools"].items())}

    def call(self, name, args):
        _, server, tool = name.split("__", 2)
        return self.servers[server].call(tool, args)

    def close(self):
        for s in self.servers.values():
            s.close()

"""Stdlib OpenAI chat gateway and Studio console."""
import argparse
import json
import re
from contextlib import nullcontext
import signal
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import uploads
from .agent import run_loop
from .mcp_client import Bridge
from .modalities import CHAT_BYTES, EFFORTS, IMAGE_COUNT, ThinkingStream, images_in
from .sandbox import Sessions, session_id
from .engine import Busy, RawAssistant, Supervisor
from .openai_tools import (ToolCallParser, ToolReplay, directed_history, history_key,
                           normalize_message, normalize_tools)
from .presets import DEFAULT, MAX_OUTPUT, PRESETS, ROOT

WEB = Path(__file__).with_name("web")
ASSETS = {"/":("index.html","text/html"), "/studio.css":("studio.css","text/css"),
          "/studio.js":("studio.js","text/javascript"), "/render.js":("render.js","text/javascript"),
          "/fonts/InterVariable.woff2": ("fonts/InterVariable.woff2", "font/woff2"),
          "/fonts/JetBrainsMono.woff2": ("fonts/JetBrainsMono.woff2", "font/woff2")}


def toggle(value, label):
    if isinstance(value, bool):
        return value
    if value in ("on","off"):
        return value == "on"
    raise ValueError(f"{label} must be on/off or boolean")


def options(body, active):
    name = body.get("model", active)
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError("model must name a MiniMesh preset")
    preset = PRESETS[name]
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise ValueError("provide 1–128 chat messages")
    effort = body.get("reasoning_effort", preset.reasoning_effort)
    if preset.reasoning_effort is not None and effort not in EFFORTS:
        raise ValueError("reasoning_effort must be off, low, high, or xhigh")
    messages = [normalize_message(m, vision=preset.engine_family == "qwen4") for m in messages]
    if len(images_in(messages)) > IMAGE_COUNT:
        raise ValueError(f"provide at most {IMAGE_COUNT} images across the conversation")
    ext = body.get("minimesh",{})
    if not isinstance(ext,dict):
        raise ValueError("minimesh must be an object")
    stream_opts = body.get("stream_options")
    if stream_opts is not None and not isinstance(stream_opts, dict):
        raise ValueError("stream_options must be an object")
    k = ext.get("spec_k", preset.spec_k)
    if k != "adaptive" and (type(k) is not int or not 0 <= k <= 5):
        raise ValueError("spec_k must be adaptive or an integer from 0 to 5")
    if preset.case == "qwen4_pp" and k != preset.spec_k:
        raise ValueError(f"this Qwen4 preset requires spec_k={preset.spec_k}")
    if preset.case == "pp_overlap_bf16" and k != 0:
        raise ValueError("PP7 supports direct decoding only")
    phase = ext.get("keepwarm_phase",preset.keepwarm_phase)
    if phase not in ("decode_only","off") or (phase != "off" and preset.case != "qwen35_tp_ring"):
        raise ValueError("decode_only keep-warm requires the TP preset")
    limit = body.get("max_completion_tokens",body.get("max_tokens",1024))
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise ValueError(f"max_tokens must be 1–{MAX_OUTPUT}")
    if body.get("temperature",0) != 0:
        raise ValueError("greedy SSR requires temperature 0")
    if body.get("n",1) != 1:
        raise ValueError("only one choice is supported")
    return name,messages,dict(k=k,phase=phase,limit=limit, **({"effort": effort} if preset.reasoning_effort else {})),toggle(ext.get("agent_mode",False),"agent_mode"),toggle(
        ext.get("include_provenance",False),"include_provenance"),toggle(body.get("stream",False),"stream")


class InvalidToolChoice(ValueError):
    pass


class Handler(BaseHTTPRequestHandler):
    server_version = "MiniMeshStudio/1"
    @property
    def engine(self):
        return self.server.engine

    def response(self, status, mime, data=None):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if data is not None:
            self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        if data is not None:
            self.wfile.write(data)

    def document(self, status, obj):
        self.response(status,"application/json; charset=utf-8",json.dumps(obj,allow_nan=False).encode())

    def error(self, status, msg):
        self.document(status,{"error":{"message":str(msg),"type":"invalid_request_error" if status<500 else "server_error"}})

    def sse(self, obj, event=None):
        payload = obj if obj == "[DONE]" else json.dumps(obj,allow_nan=False,separators=(",",":"))
        self.wfile.write(((f"event: {event}\n" if event else "")+"data: "+payload+"\n\n").encode())
        self.wfile.flush()

    def session_route(self):
        return re.fullmatch(r"/api/sessions/([A-Za-z0-9_-]{1,80})/(files|reset)(?:/([^/]+))?",
                            unquote(urlsplit(self.path).path))

    def same_origin(self):
        origin = self.headers.get("Origin")
        return not origin or urlsplit(origin).netloc == self.headers.get("Host")

    def do_DELETE(self):
        route = self.session_route()
        if not self.same_origin():
            return self.error(403, "cross-origin requests are disabled")
        if not route or route[2] != "files" or not route[3]:
            return self.error(404, "unknown route")
        try:
            with self.server.sessions.lease(route[1], create=False) as session:
                uploads.remove(session, route[3])
            self.document(200, {"deleted": route[3]})
        except FileNotFoundError:
            self.error(404, "file not found")
        except ValueError as exc:
            self.error(400, exc)
        except Busy as exc:
            self.error(409, exc)

    def do_GET(self):
        path = urlsplit(self.path).path
        route = self.session_route()
        if route and route[2] == "files" and not route[3]:
            try:
                with self.server.sessions.lease(route[1], create=False) as session:
                    items = [dict(filename=v["filename"], bytes=v["bytes"]) for v in session.files.values()]
            except FileNotFoundError:
                items = []
            except Busy as exc:
                return self.error(409, exc)
            self.document(200, {"files":items, "extensions":sorted(uploads.EXTENSIONS)})
        elif path == "/api/mcp/status":
            self.document(200, self.server.mcp.status())
        elif path in ASSETS:
            filename,mime = ASSETS[path]
            self.response(200,mime if mime == "font/woff2" else mime+"; charset=utf-8",(WEB/filename).read_bytes())
        elif path == "/v1/models":
            self.document(200,dict(object="list",data=[dict(id=m,object="model",created=0,owned_by="minimesh") for m in PRESETS]))
        elif path == "/api/presets":
            self.document(200,self.engine.status())
        elif path == "/api/telemetry":
            self.document(200,self.engine.telemetry())
        elif path == "/api/telemetry/stream":
            self.response(200,"text/event-stream")
            try:
                while not self.engine.closed:
                    self.sse(self.engine.telemetry())
                    time.sleep(1)
            except OSError:
                pass
        else:
            self.error(404,"unknown route")

    def do_POST(self):
        try:
            if not self.same_origin():
                return self.error(403,"cross-origin requests are disabled")
            route = self.session_route()
            if route and route[2] == "reset" and not route[3]:
                self.server.sessions.reset(route[1])
                return self.document(200, {"reset":True})
            if self.headers.get_content_type() != "application/json":
                return self.error(415,"use application/json")
            size = int(self.headers.get("Content-Length","0"))
            upload = route and route[2] == "files" and not route[3]
            limit = 4 * ((uploads.FILE_LIMIT + 2) // 3) + 4096 if upload else 262144
            if self.path == "/v1/chat/completions":
                limit = CHAT_BYTES
            if not 0 < size <= limit:
                return self.error(413, "request body exceeds endpoint size limit")
            self.connection.settimeout(10)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body,dict):
                raise ValueError("expected a JSON object")
            if upload:
                with self.server.sessions.lease(route[1]) as session:
                    info = uploads.put(session, body.get("filename"), body.get("content_base64"))
                self.document(201, info)
            elif self.path == "/api/presets/switch":
                self.engine.switch(body.get("preset"))
                self.document(202,self.engine.status())
            elif self.path == "/v1/chat/completions":
                model = body.get("model", self.engine.active)
                if size > 262144 and (not isinstance(model, str) or model not in PRESETS
                                      or PRESETS[model].engine_family != "qwen4"):
                    return self.error(413, "request body exceeds endpoint size limit")
                self.chat(body)
            else:
                self.error(404,"unknown route")
        except uploads.SizeLimit as exc:
            self.error(413, exc)
        except FileExistsError:
            self.error(409, "filename already exists")
        except (TypeError, ValueError, RecursionError) as exc:
            self.error(400,exc)
        except Busy as exc:
            self.error(409,exc)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        except Exception as exc:
            self.error(503,exc)

    def chat(self, body):
        model,messages,opts,agent,provenance,stream = options(body,self.engine.active)
        tools, choice, named = normalize_tools(body)
        parser = ToolCallParser(tools, named) if tools and choice != "none" else None
        effort = opts.get("effort")
        qwen4 = effort is not None
        thinking = ThinkingStream(effort) if qwen4 else None
        agent = agent and not tools and choice != "none"
        ext = body.get("minimesh", {})
        sid = ext.get("session_id", body.get("session_id"))
        if sid is not None:
            session_id(sid)
        references = [m.get("attachments", []) for m in body["messages"]]
        if "attachments" in ext:
            references[-1] = ext["attachments"]
        if any(references) and not sid:
            raise ValueError("attachments require a session_id")
        raw_parts, raw_ids = [], []
        base = dict(id="chatcmpl-"+uuid.uuid4().hex,created=int(time.time()),model=model)
        parts, trace, tokens, reasoning = [], [], [], []
        last_meta = {}
        started = False

        def check_client():
            if select.select([self.connection], [], [], 0)[0]:
                try:
                    if self.connection.recv(1, socket.MSG_PEEK):
                        return
                except OSError as exc:
                    raise ConnectionAbortedError("chat client disconnected") from exc
                raise ConnectionAbortedError("chat client disconnected")

        def event(data, label=None):
            nonlocal started
            if not started:
                self.response(200,"text/event-stream")
                started = True
                self.sse(dict(**base,object="chat.completion.chunk",choices=[
                    dict(index=0,delta={"role":"assistant"},finish_reason=None)]))
            self.sse(data,label)

        def chunk(delta, finish=None, **extra):
            event(dict(**base,object="chat.completion.chunk",choices=[dict(index=0,delta=delta,finish_reason=finish)],**extra))

        def publish(delta, meta):
            if "content" in delta and (not stream or parser or sid):
                parts.append(delta["content"])
            if "reasoning_content" in delta and (not stream or sid):
                reasoning.append(delta["reasoning_content"])
            if stream:
                context = ("input_tokens", "effective_max_tokens", "max_context_tokens", "context_used_tokens",
                           "cache_status", "cached_tokens", "prefilled_tokens")
                chunk(delta, minimesh=meta if provenance else {k:meta[k] for k in context if k in meta})

        def content(piece, meta):
            if parser:
                for delta in parser.feed(piece):
                    publish(delta, meta)
            elif piece or not qwen4:
                publish({"content": piece}, meta)

        def token(piece, meta):
            nonlocal last_meta
            last_meta = meta
            if provenance and not stream:
                tokens.append(dict(text=piece, **meta))
            if parser and not qwen4:
                raw_parts.append(piece)
                if "token_id" in meta:
                    raw_ids.append(meta["token_id"])
            if thinking and not agent:
                for channel, text in thinking.feed(piece):
                    if channel == "reasoning_content":
                        publish({channel: text}, meta)
                    else:
                        content(text, meta)
            elif agent and meta.get("reasoning"):
                publish({"reasoning_content": piece}, meta)
            else:
                content(piece, meta)

        def step(row):
            if stream:
                event(row,"agent_step")
            else:
                trace.append(row)

        try:
            lease = self.server.sessions.lease(sid) if sid else nullcontext()
            with lease as session, self.engine.conversation(model, check_client):
                check_client()
                turn = None
                if session:
                    turn = uploads.AttachmentTurn(session, messages, references, agent, self.engine.group.session)
                    messages = turn.messages
                    opts.update(session=True, agent_replay=turn.agent_replay)
                replay = self.server.tool_replay
                self.server.tool_replay = None
                if agent:
                    opts.update(mcp=self.server.mcp, python=session.python if session else self.server.sessions.ephemeral_python)
                    result = run_loop(self.engine,messages,opts,token,step,check_client=check_client)
                else:
                    history = messages
                    if parser and replay and not qwen4:
                        history = replay.extend(self.engine.group.session, tools, messages)
                    history = directed_history(history, choice, named)
                    kwargs = {"tools": tools} if parser else {}
                    if qwen4:
                        kwargs["effort"] = effort
                    result = self.engine.generate(history,opts["limit"],opts["k"],opts["phase"],False,token,**kwargs)
                check_client()
                if thinking and not agent and (tail := thinking.finish()):
                    publish({"reasoning_content": tail}, last_meta)
                if parser:
                    for delta in parser.finish(result["finish_reason"]):
                        publish(delta, result)
                message = dict(role="assistant", content="".join(parts))
                if qwen4:
                    message["reasoning_content"] = "".join(reasoning)
                if parser and parser.calls:
                    message["tool_calls"] = parser.calls
                    if not message["content"].strip():
                        message["content"] = None
                    result["finish_reason"] = "tool_calls"
                elif parser and parser.malformed:
                    result["finish_reason"] = "stop"
                if parser and choice == "required" and (parser.wrong_name or not (parser.calls or parser.malformed)):
                    raise InvalidToolChoice("model did not produce the requested function call")
                # OpenAI usage accounts for every generation. The minimesh telemetry
                # describes the writer whose context and latency the user sees.
                steps = result["model_steps"] if agent else [result]
                usage = {k: sum(s[k] for s in steps) for k in ("prompt_tokens", "completion_tokens")}
                usage["total_tokens"] = sum(usage.values())
                usage["prompt_tokens_details"] = {"cached_tokens": sum(s.get("cached_tokens", 0) for s in steps)}
                if stream:
                    include_usage = (body.get("stream_options") or {}).get("include_usage")
                    if include_usage and result["finish_reason"] == "tool_calls":
                        chunk({}, "tool_calls", minimesh=result, usage=usage)
                    else:
                        chunk({}, result["finish_reason"], minimesh=result)
                        if include_usage:
                            event(dict(**base,object="chat.completion.chunk",choices=[],usage=usage))
                    event("[DONE]")
                else:
                    self.document(200,dict(**base,object="chat.completion",choices=[dict(index=0,
                        message=message,finish_reason=result["finish_reason"])],
                        usage=usage,minimesh={**result,**({"tokens":tokens} if provenance else {}),
                                              **({"agent_steps":trace} if agent else {})}))
                if parser and raw_ids:
                    public = [*messages, normalize_message(message)]
                    raw = RawAssistant("".join(raw_parts), raw_ids)
                    self.server.tool_replay = ToolReplay(self.engine.group.session, tools, len(public),
                                                        history_key(public), [*history, raw])
                if turn:
                    turn.remember(message, opts.get("completed_history"))
                self.engine.record_completion(result)
        except InvalidToolChoice as exc:
            if not started:
                return self.error(422, exc)
            event({"error": {"message": str(exc), "type": "tool_choice_error"}})
            event("[DONE]")
        except Exception as exc:
            if not started:
                raise
            event({"error":{"message":str(exc),"type":"server_error"}})
            event("[DONE]")


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, *, sessions=None, mcp_config=None):
        self.engine = engine
        self.tool_replay = None  # read and published only under the conversation gate
        super().__init__(address, Handler)
        self.sessions = sessions or Sessions()
        self.mcp = Bridge(mcp_config)

    def server_close(self):
        super().server_close()
        if hasattr(self, "sessions"):
            self.sessions.close()
            self.mcp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",default=8080,type=int)
    parser.add_argument("--host",default="0.0.0.0")
    parser.add_argument("--preset",choices=PRESETS,default=DEFAULT)
    parser.add_argument("--qwen4-plane", choices=("tb4", "gige"), default="tb4")
    args = parser.parse_args()
    engine = Supervisor(qwen4_plane=args.qwen4_plane)
    try:
        with Gateway((args.host,args.port),engine, mcp_config=ROOT/"configs/studio_mcp.json") as http:
            def stop(signum,frame):
                threading.Thread(target=http.shutdown,daemon=True).start()
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,stop)
            engine.switch(args.preset)
            http.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()

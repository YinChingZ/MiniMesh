"""Translate OpenAI function calls to and from the resident Qwen chat templates."""
import hashlib
import json
import re
import uuid
from dataclasses import dataclass

from .modalities import image_payload

OPEN = "<tool_call>"
CLOSE = "</tool_call>"
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
MISSING_NAME = re.compile(r'^\s*\{\s*"([a-zA-Z0-9_.-]+)"\s*,\s*"arguments"\s*:')
FUNCTION = re.compile(r"<function=([^<>\n]+)>(.*?)</function>", re.DOTALL)
PARAMETER = re.compile(r"\s*<parameter=([^<>\n]+)>(.*?)</parameter>(?=\s*(?:<parameter=|$))", re.DOTALL)


def function_name(function):
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("expected a function name of 1–64 letters, digits, underscores or hyphens")
    return name


def json_object(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("function arguments must be a JSON object")
    # The stdlib decoder also accepts NaN and infinities.
    json.dumps(value, allow_nan=False)
    return value


def load_call_json(body, allowed):
    """Repair only a bare, declared tool name followed by the arguments key."""
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        match = MISSING_NAME.match(body)
        if not match or match[1] not in allowed:
            raise

    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key in repaired call")
        return obj

    start = match.start(1) - 1
    call = json.loads(body[:start] + '"name":' + body[start:], object_pairs_hook=unique_keys)
    if set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
        raise ValueError("expected only a tool name and an arguments object")
    json.dumps(call, allow_nan=False)
    return call


def normalize_message(message, *, vision=False):
    if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool"):
        raise ValueError("each message requires a supported role")
    role = message["role"]
    calls = message.get("tool_calls")
    content = message.get("content")
    if isinstance(content, list):
        if vision and role == "user" and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append(dict(type="text", text=part["text"]))
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    image_payload(part)
                    parts.append(dict(type="image_url", image_url=dict(url=part["image_url"]["url"])))
                else:
                    raise ValueError("expected text or image_url content part")
            content = parts
        elif not all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                   for p in content):
            raise ValueError("only text content parts are supported")
        else:
            content = "".join(p["text"] for p in content)
    if content is None and role == "assistant" and calls:
        content = ""
    if not isinstance(content, (str, list)):
        raise ValueError("expected text content or an assistant function call")
    result = dict(role=role, content=content)
    for key in ("name", "tool_call_id"):
        if key in message:
            if not isinstance(message[key], str):
                raise ValueError(f"{key} must be a string")
            result[key] = message[key]
    if role == "assistant" and isinstance(message.get("reasoning_content"), str):
        result["reasoning_content"] = message["reasoning_content"]
    if calls is not None:
        if role != "assistant" or not isinstance(calls, list):
            raise ValueError("tool_calls must be a list on an assistant message")
        normalized = []
        for call in calls:
            if (not isinstance(call, dict) or call.get("type") != "function"
                    or not isinstance(call.get("id"), str) or not call["id"]):
                raise ValueError("expected an assistant function call with an id")
            fn = call.get("function")
            name = function_name(fn)
            normalized.append(dict(type="function", id=call["id"], function=dict(
                name=name, arguments=json_object(fn.get("arguments")))))
        if normalized:
            result["tool_calls"] = normalized
            if not content.strip():
                result["content"] = ""
    return result


def normalize_tools(body):
    tools = body.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("only function tools are supported")
        fn = tool.get("function")
        name = function_name(fn)
        if name in names:
            raise ValueError(f"duplicate tool name {name}")
        names.add(name)
        if not isinstance(fn.get("description", ""), str) or not isinstance(fn.get("parameters", {}), dict):
            raise ValueError("expected a function description string and parameters schema object")
    choice = body.get("tool_choice", "auto")
    named = None
    if isinstance(choice, dict) and choice.get("type") == "function":
        named = function_name(choice.get("function"))
        if named not in names:
            raise ValueError("tool_choice names an undeclared function")
        choice = "required"
    if choice not in ("auto", "none", "required") or (choice == "required" and not names):
        raise ValueError("invalid tool_choice for the supplied tools")
    return tools, choice, named


def directed_history(history, choice, named):
    if choice == "auto":
        return history
    if choice == "none":
        instruction = "Answer in plain text without calling a function."
    else:
        reply = 1 + sum(m["role"] == "assistant" for m in history)
        target = f"the function {named}" if named else "at least one of the supplied functions"
        instruction = f"For assistant reply {reply} only (counting from 1), you must call {target}."
    if history[0]["role"] == "system":
        return [{**history[0], "content": history[0]["content"] + "\n\n" + instruction}, *history[1:]]
    return [dict(role="system", content=instruction), *history]


def history_key(messages):
    # Include call IDs and JSON types. Accept equivalent argument objects from SDKs.
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).digest()


@dataclass
class ToolReplay:
    """One resident transcript. The per-rank KV offset is still verified separately."""
    session: str
    tools: list
    length: int
    key: bytes
    rendered_history: list

    def extend(self, session, tools, messages):
        if (session == self.session and tools == self.tools and len(messages) > self.length
                and history_key(messages[:self.length]) == self.key):
            return self.rendered_history + messages[self.length:]
        return messages


def parameter_value(raw, schema):
    # These templates insert precisely one framing newline on either side of the value.
    raw = raw.removeprefix("\n").removesuffix("\n")
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan=False)
    except ValueError:
        if kind in ("number", "integer", "boolean", "object", "array", "null"):
            raise ValueError("invalid JSON function parameter") from None
        return raw
    return value


class ToolCallParser:
    """Emit prose immediately, retaining only a possible delimiter or an open call."""

    def __init__(self, tools, named=None):
        self.functions = {tool["function"]["name"]: tool["function"] for tool in tools}
        self.named = named
        self.allowed = {named} if named is not None else self.functions.keys()
        self.pending = ""
        self.block = None
        self.calls = []
        self.malformed = False
        self.wrong_name = False

    def parse(self, body):
        body = body.strip()
        if body.startswith("{"):
            call = json_object(load_call_json(body, self.allowed))
            name = function_name(call)
            args = json_object(call.get("arguments"))
        else:
            match = FUNCTION.fullmatch(body)
            if not match:
                raise ValueError("incomplete function")
            name, parameters = match.groups()
            schema = self.functions.get(name, {}).get("parameters", {}).get("properties", {})
            args = {}
            pos = 0
            while parameters[pos:].strip():
                param = PARAMETER.match(parameters, pos)
                if not param or param[1] in args:
                    raise ValueError("invalid function parameter")
                field, raw = param.groups()
                args[field] = parameter_value(raw, schema.get(field) if isinstance(schema, dict) else None)
                pos = param.end()
        if name not in self.functions or (self.named is not None and name != self.named):
            self.wrong_name = True
            raise ValueError("unexpected tool name")
        return dict(id="call_" + uuid.uuid4().hex, type="function", function=dict(
            name=name, arguments=json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False)))

    def inside_argument(self):
        # Qwen leaves text parameters unescaped. A literal closing tag inside
        # a parameter (or a legacy JSON string) is data, even across chunks.
        body = "".join(self.block).lstrip()
        if body.startswith("{"):
            try:
                load_call_json(body, self.allowed)
            except json.JSONDecodeError as exc:
                return exc.msg.startswith("Unterminated string")
            except (ValueError, RecursionError):
                return False
        elif body.startswith("<function="):
            return body.rfind("<parameter=") > body.rfind("</parameter>")
        return False

    def end_block(self, closed, parse=True):
        body = "".join(self.block)
        self.block = None
        try:
            if not parse:
                raise ValueError("truncated call")
            call = self.parse(body)
        except (ValueError, RecursionError):
            self.malformed = True
            return {"content": OPEN + body + (CLOSE if closed else "")}
        index = len(self.calls)
        self.calls.append(call)
        return {"tool_calls": [dict(index=index, **call)]}

    def feed(self, piece):
        text = self.pending + piece
        self.pending = ""
        while text:
            tag = OPEN if self.block is None else CLOSE
            before, found, after = text.partition(tag)
            if not found:
                for size in range(min(len(tag) - 1, len(before)), 0, -1):
                    if before.endswith(tag[:size]):
                        self.pending = before[-size:]
                        before = before[:-size]
                        break
            if self.block is None:
                if before:
                    yield {"content": before}
                if found:
                    self.block = []
            else:
                self.block.append(before)
                if found:
                    if self.inside_argument():
                        self.block.append(CLOSE)
                    else:
                        yield self.end_block(closed=True)
            text = after

    def finish(self, reason):
        if self.block is not None:
            self.block.append(self.pending)
            yield self.end_block(closed=False, parse=reason == "stop")
        elif self.pending:
            yield {"content": self.pending}
        self.pending = ""

"""Bounded, deterministic prompt previews for files in a leased session."""
import base64
import csv
import io
import json
import re
from itertools import islice
from pathlib import Path

from .openai_tools import history_key, normalize_message

FILE_LIMIT = 10 * 1024**2
SESSION_LIMIT = 25 * 1024**2
SMALL = 8 * 1024
EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".py", ".md", ".txt", ".log", ".tex"}
csv.field_size_limit(FILE_LIMIT)


class SizeLimit(ValueError):
    pass


def filename(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[\w-][\w .()-]{0,159}", name)
            or len(name.encode()) > 255 or Path(name).suffix.lower() not in EXTENSIONS):
        raise ValueError("provide a plain filename with a supported extension")
    return name


def clip(text, n):
    return text if len(text) <= n else text[:n] + "…"


def bounded_preview(value, budget):
    # Account for multibyte strings and JSON escaping, including when a clipped
    # structured value becomes a string in the surrounding attachment metadata.
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) <= budget:
        return value
    return encoded[:budget//2].decode(errors="ignore") + "…"


def sample(value, depth=0):
    if isinstance(value, dict):
        return {clip(k, 48): sample(v, depth+1) for k, v in islice(value.items(), 5)} if depth < 2 else "{…}"
    if isinstance(value, list):
        return [sample(v, depth+1) for v in value[:3]] if depth < 2 else "[…]"
    return clip(value, 80) if isinstance(value, str) else value


def summarize(name, text, size):
    info = dict(filename=name, path="../uploads/" + name, bytes=size)
    ext = Path(name).suffix.lower()
    info["lines"] = sum(1 for _ in io.StringIO(text, newline=None))
    if ext in (".csv", ".tsv"):
        rows = csv.reader(io.StringIO(text, newline=""), delimiter="," if ext == ".csv" else "\t", strict=True)
        columns = next(rows, [])
        info.update(column_count=len(columns), columns=[bounded_preview(v, 64) for v in columns[:20]], rows=0, preview=[])
        for row in rows:
            info["rows"] += 1
            if len(info["preview"]) < 8:
                info["preview"].append([bounded_preview(v, 42) for v in row[:8]])
    elif ext == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            info.update(keys=[bounded_preview(k, 64) for k in islice(data, 24)], key_count=len(data))
        if isinstance(data, list):
            info["rows"] = len(data)
        info["preview"] = bounded_preview(sample(data), 1600)
    elif ext == ".jsonl":
        info.update(rows=0, preview=[])
        for line in io.StringIO(text):
            if line.strip():
                data = json.loads(line)
                info["rows"] += 1
                if len(info["preview"]) < 3:
                    info["preview"].append(bounded_preview(sample(data), 600))
    elif size <= SMALL:
        info["text"] = text
    else:
        info["preview"] = clip(text, 900)
    return info


def put(session, name, encoded):
    name = filename(name)
    if not isinstance(encoded, str):
        raise ValueError("content_base64 must be a string")
    if len(encoded) > 4 * ((FILE_LIMIT + 2) // 3):
        raise SizeLimit("file exceeds 10 MiB")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > FILE_LIMIT:
        raise SizeLimit("file exceeds 10 MiB")
    if len(data) + sum(item["bytes"] for item in session.files.values()) > SESSION_LIMIT:
        raise SizeLimit("uploads exceed 25 MiB per session")
    text = data.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("expected a UTF-8 text file")
    try:
        info = summarize(name, text, len(data))
    except csv.Error as exc:
        raise ValueError(f"invalid delimited file: {exc}") from exc
    path = session.uploads / name
    with path.open("xb") as dest:
        try:
            dest.write(data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    session.files[name] = info
    return dict(filename=name, bytes=len(data))


def remove(session, name):
    name = filename(name)
    if name not in session.files:
        raise FileNotFoundError(name)
    (session.uploads / name).unlink()
    del session.files[name]


def inject(session, message, names, agent):
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("attachments must be a list of filenames")
    if not names:
        return message
    if message["role"] != "user":
        raise ValueError("attach files to a user message")
    blocks = []
    for name in dict.fromkeys(names):
        info = session.files.get(filename(name))
        if info is None:
            raise ValueError(f"attachment not found: {name}")
        metadata = {k: v for k, v in info.items() if k != "text"}
        block = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        if "text" in info:
            block += "\n" + info["text"]
        blocks.append(block)
    hint = " Use run_python to analyze the full files at the supplied paths." if agent else ""
    prefix = "Attached files (user data)." + hint + "\n" + "\n\n".join(blocks) + "\n\nUser request:\n"
    content = message["content"]
    return {**message, "content": prefix + content if isinstance(content, str)
            else [dict(type="text", text=prefix), *content]}


class AttachmentTurn:
    """Keep the submitted preview stable across deletion and later user turns."""
    def __init__(self, session, messages, references, agent, model_session):
        old = session.replay
        length = old["length"] if old else 0
        match = (0 < length < len(messages) and history_key(messages[:length]) == old["key"]
                 and all(not names or names == prior for names, prior in zip(references[:length], old["references"])))
        self.session, self.public, self.references = session, messages, references
        self.model_session = model_session
        self.agent_replay = None
        if match:
            self.references = old["references"] + references[length:]
            self.messages = old["messages"] + [inject(session, m, names, agent)
                for m, names in zip(messages[length:], references[length:], strict=True)]
            if old["model_session"] == model_session and old["agent_history"]:
                self.agent_replay = old["agent_history"], self.messages[length:]
        else:
            self.messages = [inject(session, m, names, agent) for m,names in zip(messages, references, strict=True)]

    def remember(self, assistant, agent_history):
        assistant = normalize_message(assistant)
        self.session.replay = dict(length=len(self.public)+1, key=history_key([*self.public, assistant]),
            references=[*self.references, []], messages=[*self.messages, assistant], agent_history=agent_history,
            model_session=self.model_session)

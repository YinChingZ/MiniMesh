"""Read-only MCP stdio server for the four public MiniMesh project trees."""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TREES = ("minimesh", "docs", "configs", "scripts")
TEXT = {".py", ".md", ".txt", ".json", ".js", ".html", ".css", ".sh", ".yaml", ".yml", ".toml", ".csv", ".tex"}
VERSION = "2025-06-18"
TOOLS = [
    dict(name="list_project_files", description="List project text files under minimesh, docs, configs or scripts.",
         inputSchema=dict(type="object", properties={"subdir": {"type":"string", "default":"."}}, additionalProperties=False)),
    dict(name="read_project_file", description="Read numbered lines from a project text file.",
         inputSchema=dict(type="object", properties={"path":{"type":"string"}, "start_line":{"type":"integer","minimum":1},
                          "max_lines":{"type":"integer","minimum":1,"maximum":120}}, required=["path"], additionalProperties=False)),
]


def checked(value):
    if not isinstance(value, str):
        raise ValueError("expected a relative path")
    rel = Path(value)
    if rel.is_absolute() or not rel.parts or rel.parts[0] not in TREES or any(p.startswith(".") for p in rel.parts):
        raise ValueError("path outside permitted project directories")
    path = ROOT / rel
    if path.resolve(strict=True) != path:
        raise ValueError("symbolic links are excluded")
    return path


def list_project_files(subdir="."):
    roots = [ROOT/t for t in TREES if (ROOT/t).is_dir()] if subdir == "." else [checked(subdir)]
    results = []
    for directory in roots:
        if not directory.is_dir():
            raise ValueError("expected a project directory")
        for p in sorted(directory.rglob("*")):
            if p.suffix.lower() in TEXT and p.is_file() and p.resolve() == p and not any(
                    s.startswith(".") for s in p.relative_to(ROOT).parts):
                results.append(str(p.relative_to(ROOT)))
                if len(results) == 160:
                    return "\n".join(results) + "\n[listing truncated]"
    return "\n".join(results)


def read_project_file(path, start_line=1, max_lines=120):
    p = checked(path)
    if p.suffix.lower() not in TEXT or not p.is_file():
        raise ValueError("expected a project text file")
    if type(start_line) is not int or start_line < 1 or type(max_lines) is not int or not 1 <= max_lines <= 120:
        raise ValueError("start_line must be positive and max_lines must be 1–120")
    with p.open(encoding="utf-8") as stream:
        rows = itertools.islice(stream, start_line-1, start_line-1+max_lines)
        return "\n".join(f"{i}: {line.rstrip()[:1000]}" for i,line in enumerate(rows, start_line))


def serve(source, destination):
    initialized = False
    for line in source:
        ident = None
        try:
            req = json.loads(line)
            method, ident = req["method"], req.get("id")
            if req.get("jsonrpc") != "2.0":
                raise ValueError("JSON-RPC 2.0 required")
            if method == "notifications/initialized":
                initialized = True
                continue
            if ident is None:
                continue
            if method == "initialize":
                result = dict(protocolVersion=VERSION, capabilities={"tools":{}}, serverInfo={"name":"repo_docs","version":"1"})
            elif method == "ping":
                result = {}
            elif initialized and method == "tools/list":
                result = {"tools": TOOLS}
            elif initialized and method == "tools/call":
                params = req["params"]
                tool = {"list_project_files":list_project_files, "read_project_file":read_project_file}[params["name"]]
                try:
                    content = tool(**params.get("arguments", {}))
                    result = dict(content=[{"type":"text", "text":content}])
                except (TypeError, ValueError, OSError) as exc:
                    result = dict(isError=True, content=[{"type":"text", "text":str(exc)}])
            else:
                raise KeyError(method)
            response = dict(result=result)
        except KeyError:
            response = dict(error=dict(code=-32601, message="Unknown method or tool"))
        except (ValueError, TypeError) as exc:
            response = dict(error=dict(code=-32602, message=str(exc)))
        print(json.dumps(dict(jsonrpc="2.0", id=ident, **response)), file=destination, flush=True)


if __name__ == "__main__":
    serve(sys.stdin, sys.stdout)

"""Line-delimited MCP for the Studio stdlib plugins."""
import json
import sys

VERSION = "2025-06-18"
MAX_FRAME = 1024 * 1024


def tool(function, description, properties, required=()):
    schema = dict(type="object", properties=properties, additionalProperties=False)
    if required:
        schema["required"] = list(required)
    return function, dict(name=function.__name__, description=description, inputSchema=schema)


def bounded(value, name, low, high):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return max(low, min(value, high))


def serve(name, tools):
    methods = {fn.__name__: fn for fn, _ in tools}
    initialized = False
    for line in sys.stdin:
        ident = None
        try:
            request = json.loads(line)
            ident, method = request.get("id"), request["method"]
            if request.get("jsonrpc") != "2.0":
                raise ValueError("JSON-RPC 2.0 required")
            if ident is None:
                if method == "notifications/initialized":
                    initialized = True
                continue
            if method == "initialize":
                result = dict(protocolVersion=VERSION, capabilities={"tools": {}},
                              serverInfo={"name": name, "version": "1"})
            elif method == "ping":
                result = {}
            elif initialized and method == "tools/list":
                result = {"tools": [spec for _, spec in tools]}
            elif initialized and method == "tools/call":
                params = request["params"]
                fn = methods[params["name"]]
                try:
                    value = fn(**params.get("arguments", {}))
                    result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]}
                except Exception as exc:
                    result = {"isError": True, "content": [{"type": "text", "text": str(exc) or type(exc).__name__}]}
            else:
                raise KeyError(method)
            response = {"result": result}
        except KeyError:
            response = {"error": {"code": -32601, "message": "Unknown method or tool"}}
        except (AttributeError, ValueError, TypeError) as exc:
            response = {"error": {"code": -32602, "message": str(exc)}}
        envelope = dict(jsonrpc="2.0", id=ident, **response)
        frame = json.dumps(envelope, ensure_ascii=False).encode("utf-8", "backslashreplace")
        if len(frame) + 1 > MAX_FRAME:
            envelope["result"] = dict(isError=True, content=[
                {"type": "text", "text": "Result exceeds the 1 MiB MCP frame. Request fewer or shorter results."}])
            frame = json.dumps(envelope).encode()
        print(frame.decode("utf-8"), flush=True)

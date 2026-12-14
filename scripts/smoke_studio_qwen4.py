"""Record the Q3 Studio API gates against a running seven-node service."""

import argparse
import os
import sys
import base64
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import shlex
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

V1 = "moe-35b-adaptive"
QWEN4 = "qwen4-35b-a3b"
NODES = tuple(f"mini{i:02}" for i in range(1, 8))
IMAGE_PROMPT = "Describe the shapes, colors, and text in this image in detail in English."
QUESTION = "What is 17 × 19? Give the number in your final answer."
TOOLS = [dict(type="function", function=dict(name="lookup_weather", description="Get weather in a city",
             parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


class Smoke:
    def __init__(self, base, output):
        self.base, self.output = base, output
        self.audit = []
        self.requests = []

    def call(self, path, body=None):
        request = Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                          headers={"Content-Type": "application/json"})
        started = monotonic()
        with urlopen(request, timeout=600) as reply:
            raw = reply.read().decode()
        elapsed_ms = (monotonic() - started) * 1000
        if raw.startswith("data:"):
            events = [json.loads(line[6:]) for line in raw.splitlines()
                      if line.startswith("data: ") and line[6:] != "[DONE]"]
            return dict(ms=elapsed_ms, done="data: [DONE]" in raw, events=events)
        return dict(ms=elapsed_ms, **json.loads(raw))

    def status(self):
        return self.call("/api/presets")

    def chat(self, model, messages, **options):
        body = dict(model=model, messages=messages, temperature=0, **options)
        try:
            response = self.call("/v1/chat/completions", body)
        except HTTPError as error:
            response = dict(http=error.code, error=json.loads(error.read()))
        self.requests.append(dict(body=body, response=response))
        save(self.output / "studio_api_capture.json", self.requests)
        return response

    def wait(self, model):
        deadline = monotonic() + 180
        while monotonic() < deadline:
            status = self.status()
            if status["state"] == "error":
                raise RuntimeError(status["error"])
            if status["state"] == "ready" and status["active"] == model:
                return status
            sleep(.25)
        raise TimeoutError(f"preset did not become ready: {model}")

    def switch(self, model):
        old = self.status()
        start_epoch, started = time(), monotonic()
        self.call("/api/presets/switch", dict(preset=model))
        try:
            new = self.wait(model)
        except Exception:
            new = self.status()
            raise
        finally:
            row = dict(source=old, target=new, client_seconds=monotonic() - started,
                       start_epoch=start_epoch, ready_epoch=time())
            if old["pids"]:
                with ThreadPoolExecutor(7) as pool:
                    row["old_pid_exists"] = dict(zip(old["pids"], pool.map(
                        pid_exists, old["pids"].items()), strict=True))
            self.audit.append(row)
            save(self.output / "hot_switch_audit.json", self.audit)

    def legacy(self, tag):
        start_epoch = time()
        messages = [dict(role="user", content="Reply with just the word OK.")]
        first = self.chat(V1, messages, max_tokens=32)
        second = self.chat(V1, [*messages, first["choices"][0]["message"],
                                dict(role="user", content="Reply with just the word YES.")], max_tokens=32)
        save(self.output / f"v1_{tag}.json", dict(first=first, second=second,
                                               start_epoch=start_epoch, end_epoch=time()))

    def image(self):
        image = base64.b64encode((self.output / "parity_input.png").read_bytes()).decode()
        parts = [dict(type="text", text=IMAGE_PROMPT),
                 dict(type="image_url", image_url=dict(url="data:image/png;base64," + image))]
        response = self.chat(QWEN4, [dict(role="user", content=parts)], reasoning_effort="off",
                             max_tokens=32, minimesh=dict(include_provenance=True))
        parity = dict(distributed=response, oracle=None)
        if response.get("choices"):
            history = [dict(role="user", content=parts), response["choices"][0]["message"],
                       dict(role="user", content="What exact text is printed in the picture?")]
            parity["follow_up"] = self.chat(QWEN4, history, reasoning_effort="off", max_tokens=48)
        save(self.output / "multimodal_parity_32tok.json", parity)

    def reasoning(self):
        rows = {}
        for effort in ("off", "low", "high", "xhigh"):
            response = self.chat(QWEN4, [dict(role="user", content=QUESTION)], reasoning_effort=effort,
                                 max_tokens=512, stream=True, stream_options=dict(include_usage=True))
            deltas = [choice["delta"] for event in response.get("events", []) for choice in event.get("choices", [])]
            final = next((event["minimesh"] for event in response.get("events", [])
                          if any(choice["finish_reason"] for choice in event.get("choices", []))), {})
            rows[effort] = dict(metrics=final, ms=response.get("ms"), done=response.get("done", False),
                                reasoning="".join(d.get("reasoning_content", "") for d in deltas),
                                content="".join(d.get("content", "") for d in deltas))
            save(self.output / "reasoning_effort_4levels.json", rows)
        response = self.chat(QWEN4, [dict(role="user", content=QUESTION)], reasoning_effort="high",
                             max_tokens=512)
        message = response.get("choices", [{}])[0].get("message", {})
        rows["high"]["nonstream_matches_sse"] = (
            message.get("reasoning_content") == rows["high"]["reasoning"]
            and message.get("content") == rows["high"]["content"]
        )
        save(self.output / "reasoning_effort_4levels.json", rows)

    def tools(self):
        rows = {}
        for streaming in (False, True):
            user = [dict(role="user", content="Use lookup_weather with city Taipei. Report its temperature.")]
            call = self.chat(QWEN4, user, reasoning_effort="off", tools=TOOLS, tool_choice="required",
                             stream=streaming, max_tokens=128)
            if streaming:
                calls = [item for event in call.get("events", []) for choice in event.get("choices", [])
                         for item in choice["delta"].get("tool_calls", [])]
            else:
                calls = call.get("choices", [{}])[0].get("message", {}).get("tool_calls", [])
            row = dict(call=call, result=None)
            rows["stream" if streaming else "nonstream"] = row
            if calls:
                assistant = dict(role="assistant", content=None,
                                 tool_calls=[{k: v for k, v in c.items() if k != "index"} for c in calls])
                result = dict(role="tool", tool_call_id=calls[0]["id"], content='{"temperature_c":24}')
                row["result"] = self.chat(QWEN4, [*user, assistant, result], reasoning_effort="off",
                                          tools=TOOLS, stream=streaming, max_tokens=128)
            save(self.output / "openai_tools_and_api_smoke.json", rows)
        rows["mcp_status"] = self.call("/api/mcp/status")
        rows["mcp"] = self.chat(QWEN4, [dict(role="user", content=(
            "Call mcp__local_memory__search_memory with query MiniMesh, then summarize the result."
        ))], reasoning_effort="off", max_tokens=128, minimesh=dict(agent_mode=True))
        malformed = [dict(role="user", content=[dict(type="image_url",
                     image_url=dict(url="http://169.254.169.254/image.png"))])]
        rows["remote_image_rejection"] = self.chat(QWEN4, malformed, max_tokens=8)
        save(self.output / "openai_tools_and_api_smoke.json", rows)


def pid_exists(item):
    node, pid = item
    args = ["/bin/ps", "-p", str(pid), "-o", "pid="]
    if node != "mini01":
        args = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=5", node, *args]
    result = subprocess.run(args, capture_output=True, text=True, timeout=7)
    if result.returncode == 1 and not result.stdout.strip():
        return False
    if result.returncode != 0:
        raise RuntimeError(f"{node} PID check: {result.stderr.strip()}")
    return True


@contextmanager
def wired_recording(output):
    code = r"""
import json
import re
import select
import subprocess
import sys
import time

while True:
    raw = subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=2)
    page_size = int(re.search(r'page size of (\d+)', raw)[1])
    sample = {'epoch': time.time()}
    for key, label in [('wired_bytes', 'Pages wired down'), ('swap_in', 'Swapins'), ('swap_out', 'Swapouts')]:
        sample[key] = page_size * int(re.search(rf'^{label}:\s+(\d+)', raw, re.M)[1])
    print(json.dumps(sample), flush=True)
    if select.select([sys.stdin], [], [], .2)[0] and not sys.stdin.read(1):
        break
"""
    directory = output / "wired_samples"
    directory.mkdir(exist_ok=True)
    with ExitStack() as stack:
        procs = []
        try:
            for node in NODES:
                args = [os.environ.get("MINIMESH_PYTHON", sys.executable), "-Bu", "-c", code]
                if node != "mini01":
                    args = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5", node, shlex.join(args)]
                out = stack.enter_context((directory / f"{node}.jsonl").open("w"))
                err = stack.enter_context((directory / f"{node}.stderr").open("w"))
                procs.append(subprocess.Popen(args, stdin=subprocess.PIPE, stdout=out, stderr=err))
            yield
        finally:
            for proc in procs:
                proc.stdin.close()
            for proc in procs:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    smoke = Smoke(args.base, args.output)
    with wired_recording(args.output):
        smoke.wait(V1)
        smoke.legacy("before")
        try:
            smoke.switch(QWEN4)
            smoke.image()
            smoke.reasoning()
            smoke.tools()
        finally:
            smoke.switch(V1)
            smoke.legacy("after")


if __name__ == "__main__":
    main()

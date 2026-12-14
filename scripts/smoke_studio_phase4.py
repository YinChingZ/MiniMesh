"""Exercise real uploaded data, a persistent Python namespace, L1 and the repo MCP server."""
import argparse
import os
import base64
import json
import uuid
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree

MODEL = "moe-35b-adaptive"


def request(url, method="GET", body=None):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(url, data=data, method=method, headers={"Content-Type":"application/json"}), timeout=300) as response:
        return json.load(response)


def run(base):
    status = request(base + "/api/presets")
    assert status["state"] == "ready" and status["active"] == MODEL and len(status["pids"]) == 7, status
    sid = uuid.uuid4().hex
    root = base + "/api/sessions/" + sid
    url = base + "/v1/chat/completions"
    history = []
    def turn(prompt, attachments=None):
        history.append(dict(role="user",content=prompt))
        ext = dict(session_id=sid,agent_mode=True)
        if attachments:
            ext["attachments"] = attachments
        data = request(url,"POST",dict(model=MODEL,messages=history,minimesh=ext,temperature=0,max_tokens=192))
        choice, = data["choices"]
        assert choice["finish_reason"] == "stop", choice
        history.append(choice["message"])
        return data["minimesh"], choice["message"]["content"]
    def tool_result(meta, name):
        rows = meta["agent_steps"]
        result, = [s["result"] for s in rows if s["name"] == name and s["kind"] == "tool_result"]
        assert not result.get("error") and not result.get("returncode"), result
        return result
    try:
        csv = "group,value\n" + "".join(f"{'control' if i%2==0 else 'sampled'},{2*(i%4+1)}\n" for i in range(1000))
        info = request(root+"/files","POST",dict(filename="metrics.csv",content_base64=base64.b64encode(csv.encode()).decode()))
        assert info["bytes"] > 8192 and request(root+"/files")["files"] == [info]
        first, answer1 = turn("Call run_python exactly once. Load ../uploads/metrics.csv using csv.DictReader into "
            "a global list named rows. Print len(rows) and the sum of int(r['value']) over rows. Report both as digits.",
            ["metrics.csv"])
        obs = tool_result(first,"run_python")
        assert "1000" in obs["stdout"] and "5000" in obs["stdout"], obs
        # The only source left for the chart is the worker namespace. Replay must also
        # preserve the original attachment preview even after removal.
        request(root+"/files/metrics.csv","DELETE")
        second, answer2 = turn("Use run_python exactly once. Reuse the existing global list rows from the previous "
            "Python call without reading any files. Sum integer value by group. Use plot_bars to write output.svg "
            "with the group names as labels and their two totals as bar heights. Print the totals.")
        plot = tool_result(second,"run_python")
        artifact, = [a for a in plot["artifacts"] if a["name"] == "output.svg"]
        svg = base64.b64decode(artifact["image"].split(",")[1],validate=True)
        doc = ElementTree.fromstring(svg)
        assert doc.tag.endswith("svg") and {"control","sampled","2000","3000"} <= {e.text for e in doc.iter()}, plot["stdout"]
        planner = second["model_steps"][0]
        assert planner["phase"] == "planner" and planner["cache_status"] == "tail_hit" and planner["cached_tokens"] > 0, planner

        third, answer3 = turn("Call mcp__repo_docs__read_project_file exactly once for minimesh/studio/presets.py, "
            "starting at line 6, max_lines 6. Use those lines to give the exact integer values of CONTEXT and MIN_HEADROOM.")
        source = tool_result(third,"mcp__repo_docs__read_project_file")["text"]
        assert "CONTEXT = 16384" in source and "MIN_HEADROOM = 64" in source and "16384" in answer3.replace(",","") and "64" in answer3
        result = dict(preset=MODEL,nodes=list(sorted(status["pids"])),session_id=sid,upload=info,
            turn1=dict(answer=answer1,stdout=obs["stdout"],steps=first["model_steps"]),
            turn2=dict(answer=answer2,stdout=plot["stdout"],svg_bytes=len(svg),steps=second["model_steps"],
                       code=next(s["arguments"]["code"] for s in second["agent_steps"] if s["kind"]=="tool_call" and s["name"]=="run_python")),
            mcp=dict(answer=answer3,source=source),svg_base64=base64.b64encode(svg).decode())
    finally:
        request(root+"/reset","POST",{})
    assert not (Path("/tmp/minimesh_studio_sessions")/sid).exists()
    return {**result, "session_reset":True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-url", default=os.environ.get("MINIMESH_STUDIO_URL", "http://127.0.0.1:8080").rstrip("/"))
    print(json.dumps(run(cli.parse_args().base_url),indent=2,ensure_ascii=False))

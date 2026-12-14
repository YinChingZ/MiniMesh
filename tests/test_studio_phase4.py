import base64
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from minimesh.studio import uploads
from minimesh.studio.engine import Busy, Supervisor
from minimesh.studio.mcp_client import Bridge
from minimesh.studio.presets import ROOT
from minimesh.studio.sandbox import ROOT as SESSION_ROOT, Sessions
from minimesh.studio.server import Gateway
from tests.test_studio_api import TestGroup


@pytest.fixture
def manager():
    SESSION_ROOT.mkdir(mode=0o700, exist_ok=True)
    temp = tempfile.TemporaryDirectory(dir=SESSION_ROOT)
    registry = Sessions(Path(temp.name))
    try:
        yield registry
    finally:
        registry.close()
        temp.cleanup()


def encode(value):
    return base64.b64encode(value if isinstance(value, bytes) else value.encode()).decode()


darwin = pytest.mark.skipif(sys.platform != "darwin", reason="requires Darwin Seatbelt")


@darwin
def test_worker_namespace_artifacts_and_reset(manager):
    with manager.lease("one") as s:
        assert s.python("x = 42")["returncode"] == 0
        assert s.python("print(x * 2)")["stdout"] == "84\n"
        pic = s.python('plot_bars([x, 84]); import shutil; shutil.copyfile("output.svg", "other.svg")')
        assert {a["name"] for a in pic["artifacts"]} == {"output.svg","other.svg"}
        assert base64.b64decode(pic["image"].split(",")[1]).startswith(b"<svg")
        assert "image" not in s.python("print(x)")
        assert [a["name"] for a in s.python("plot_bars([7,8])")["artifacts"]] == ["output.svg"]
        assert s.python('def twice(i): return i*2')["returncode"] == 0
        assert s.python('print(twice(x))')["stdout"] == "84\n"
        pid = s.worker.proc.pid
    with manager.lease("two") as other:
        assert other.python('print("x" in globals())')["stdout"] == "False\n"
    manager.reset("one")
    assert not s.path.exists() and other.path.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@darwin
def test_ten_second_timeout_crash_and_recovery(manager):
    with manager.lease("timed") as s:
        start = time.monotonic()
        result = s.python('import time; x=42; time.sleep(40)')
        assert 9.8 <= time.monotonic()-start < 12
        assert result["timed_out"] and "reset" in result["error"]
        assert s.python('print("x" in globals())')["stdout"] == "False\n"
        result = s.python("import os; os._exit(3)")
        assert result["returncode"] and "reset" in result["error"]
        assert s.python("print(42)")["stdout"] == "42\n"


@darwin
def test_session_access_boundaries_and_stateless_calls(manager):
    with manager.lease("private") as other:
        uploads.put(other, "data.txt", encode("private"))
    with manager.lease("own") as s:
        uploads.put(s, "data.txt", encode("mine"))
        assert s.python('print(open("../uploads/data.txt").read())')["stdout"] == "mine\n"
        assert s.python('open("../uploads/data.txt","w")')["returncode"]
        assert s.python(f'open({str(other.uploads/"data.txt")!r}).read()')["returncode"]
        assert s.python('import os; print(os.getenv("SSH_AUTH_SOCK"),os.getcwd(),os.getenv("HOME"))')["stdout"].startswith(
            "None " + str(s.path/"work"))
    assert manager.ephemeral_python("x=42")["returncode"] == 0
    assert manager.ephemeral_python('print("x" in globals())')["stdout"] == "False\n"
    assert set(p.name for p in manager.root.iterdir()) == {"private","own"}


def test_lru_and_ttl_respect_active_leases(tmp_path):
    sessions = Sessions(tmp_path/"sessions", ttl=.08, capacity=2)
    try:
        with sessions.lease("a") as a:
            with sessions.lease("b"):
                with pytest.raises(Busy), sessions.lease("busy"):
                    pass
            with sessions.lease("c"):
                assert not (sessions.root/"b").exists() and a.path.exists()
            until = time.monotonic()+2
            while (sessions.root/"c").exists() and time.monotonic() < until:
                time.sleep(.03)
            assert not (sessions.root/"c").exists() and a.path.exists()
    finally:
        sessions.close()


def test_upload_summaries_preserve_content_and_bound_large_inputs(manager):
    with manager.lease("files") as s:
        text = "print('π')\n" * 35
        uploads.put(s, "notes.py", encode(text))
        msg = {"role":"user","content":"analyze"}
        small = uploads.inject(s,msg,["notes.py"],True)
        assert text in small["content"] and "../uploads/notes.py" in small["content"]
        assert small["content"].endswith("analyze") and msg["content"] == "analyze"
        csv = 'name,value\n"two\nlines",0\n' + ''.join(f'r{i},{i}\n' for i in range(1,3000))
        uploads.put(s,"metrics.csv",encode(csv))
        info = s.files["metrics.csv"]
        assert info["rows"] == 3000 and info["lines"] == 3002 and info["columns"] == ["name","value"]
        assert len(info["preview"]) == 8 and info["preview"][0] == ["two\nlines","0"]
        preview = uploads.inject(s,msg,["metrics.csv"],True)["content"]
        assert len(preview) < 1000 and "r2999" not in preview and "run_python" in preview
        for name, data in [("a.json",'{"features":[1,2]}'),("b.jsonl",'{"a":1}\n{"b":2}'),("c.tsv","k\tv\n1\t2")]:
            uploads.put(s,name,encode(data))
            assert "text" not in s.files[name]
        assert s.files["a.json"]["keys"] == ["features"] and s.files["b.jsonl"]["rows"] == 2
        with pytest.raises(FileExistsError):
            uploads.put(s,"a.json",encode("{}"))


@pytest.mark.parametrize("bad",["../outside.csv","/tmp/file.csv","a/b.csv",".hidden.py","foo.pdf","file.exe","x\\f.txt"])
def test_filename_rejected(manager,bad):
    with manager.lease("files") as s, pytest.raises(ValueError):
        uploads.put(s,bad,encode("value"))


def test_upload_quota_and_invalid_data_are_atomic(manager):
    with manager.lease("files") as s:
        with pytest.raises(uploads.SizeLimit):
            uploads.put(s,"big.txt",encode(b"x"*(uploads.FILE_LIMIT+1)))
        for name in ("a.txt","b.txt"):
            uploads.put(s,name,encode(b"x"*uploads.FILE_LIMIT))
        with pytest.raises(uploads.SizeLimit):
            uploads.put(s,"extra.txt",encode(b"x"*(5*1024**2+1)))
        assert not (s.uploads/"extra.txt").exists()
        uploads.remove(s,"b.txt")
        for n,v in [("bad.txt","!"),("bad.json",encode("{")),("binary.txt",encode(b"\xff"))]:
            with pytest.raises(ValueError):
                uploads.put(s,n,v)
        assert {p.name for p in s.uploads.iterdir()} == {"a.txt"}


def test_attachment_snapshot_survives_file_removal(manager):
    msg = dict(role="user",content="read file")
    answer = dict(role="assistant",content="got it")
    with manager.lease("snapshot") as s:
        uploads.put(s,"note.md",encode("original"))
        first = uploads.AttachmentTurn(s,[msg],[["note.md"]],True,"group")
        first.remember(answer,["hidden-history"])
        uploads.remove(s,"note.md")
        second = uploads.AttachmentTurn(s,[msg,answer,msg],[[],[],[]],True,"group")
        assert second.messages[0] == first.messages[0] and second.agent_replay == (["hidden-history"],[msg])
        altered = uploads.AttachmentTurn(s,[dict(role="user",content="edited"),answer,msg],[[],[],[]],True,"group")
        assert altered.agent_replay is None and "original" not in str(altered.messages)


def wait_discovery(bridge):
    end = time.monotonic()+4
    while any(s["state"] == "connecting" for s in bridge.status()["servers"].values()) and time.monotonic()<end:
        time.sleep(.01)


def test_mcp_handshake_paths_crash_and_discovery_timeout(tmp_path):
    config = json.loads((ROOT/"configs/studio_mcp.json").read_text())
    # Exercise handshake failures independently of the shipped plugin inventory.
    config = {"servers": {"repo_docs": config["servers"]["repo_docs"]}}
    config["servers"].update(broken={"command":"/nonexistent/minimesh_mcp"}, off={"enabled":False},
        stalled={"command":"{python}","args":["-IBc","import time;time.sleep(40)"]})
    path = tmp_path/"config.json"
    path.write_text(json.dumps(config))
    started = time.monotonic()
    bridge = Bridge(path,timeout=.3)
    try:
        assert time.monotonic()-started < .2
        wait_discovery(bridge)
        statuses = bridge.status()["servers"]
        assert {k:s["state"] for k,s in statuses.items()} == {"repo_docs":"ready","broken":"offline","off":"disabled","stalled":"offline"}
        t = bridge.tools()
        read = "mcp__repo_docs__read_project_file"
        assert read in t and "description" in t[read]
        assert "minimesh/studio/agent.py" in bridge.call("mcp__repo_docs__list_project_files",{"subdir":"minimesh/studio"})["text"]
        assert "CONTEXT = 16384" in bridge.call(read,dict(path="minimesh/studio/presets.py",start_line=9,max_lines=1))["text"]
        assert "error" in bridge.call(read,dict(path="docs/../.git/config"))
        assert "error" in bridge.call(read,dict(path="/etc/hosts"))
        bridge.servers["repo_docs"].proc.kill()
        bridge.servers["repo_docs"].proc.wait()
        assert read not in bridge.tools()
    finally:
        bridge.close()


def test_http_file_lifecycle_and_mcp_status(manager):
    engine = Supervisor(factory=TestGroup,monitor=False)
    server = Gateway(("127.0.0.1",0),engine,sessions=manager,mcp_config=ROOT/"configs/studio_mcp.json")
    thread = threading.Thread(target=server.serve_forever,kwargs={"poll_interval":.02})
    thread.start()
    base = "http://%s:%s" % server.server_address
    def req(endpoint, method="GET", body=None, **headers):
        r = urllib.request.Request(base+endpoint, json.dumps(body).encode() if body is not None else None,
                                   method=method, headers={"Content-Type":"application/json",**headers})
        return json.load(urllib.request.urlopen(r,timeout=3))
    try:
        p = "/api/sessions/integration/files"
        assert req(p)["files"] == [] and not (manager.root/"integration").exists()
        assert req(p,"POST",{"filename":"test.csv","content_base64":encode("id,value\n1,2")})["bytes"] == 12
        assert req(p)["files"][0]["filename"] == "test.csv"
        wait_discovery(server.mcp)
        assert req("/api/mcp/status")["servers"]["repo_docs"]["state"] == "ready"
        with pytest.raises(urllib.error.HTTPError) as exc:
            req(p+"/test.csv","DELETE",Origin="http://other.test")
        assert exc.value.code == 403
        assert req(p+"/test.csv","DELETE")["deleted"] == "test.csv" and req(p)["files"] == []
        assert req("/api/sessions/integration/reset","POST")["reset"] and not (manager.root/"integration").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        engine.close()


def test_mcp_call_deadline_and_observation_limit(tmp_path):
    code = """import json,sys,time
for line in sys.stdin:
 r=json.loads(line)
 method=r['method']
 if 'id' not in r: continue
 if method=='initialize': v={'protocolVersion':'2025-06-18','capabilities':{'tools':{}}}
 elif method=='tools/list':
  name='second' if 'cursor' in r['params'] else 'first'
  v={'tools':[{'name':name,'inputSchema':{'type':'object'}}]}
  if name=='first': v['nextCursor']='two'
 else:
  if r['params']['name']=='second':time.sleep(20)
  v={'content':[{'type':'text','text':'X'*9000}]}
 print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':v}),flush=True)
"""
    path = tmp_path/"mcp.json"
    path.write_text(json.dumps({"servers":{"demo":{"command":"{python}","args":["-IBuc",code]}}}))
    bridge = Bridge(path,timeout=.3)
    try:
        wait_discovery(bridge)
        assert set(bridge.tools()) == {"mcp__demo__first", "mcp__demo__second"}
        observation = bridge.call("mcp__demo__first",{})["text"]
        assert len(observation) < 6000 and observation.endswith("[truncated]")
        start = time.monotonic()
        assert "timed out" in bridge.call("mcp__demo__second",{})["error"]
        assert time.monotonic()-start < 2 and bridge.tools() == {}
    finally:
        bridge.close()

def test_structured_summary_bounds_unusual_json_values(manager):
    with manager.lease("numbers") as session:
        # Nested preview branches can contain many individually legal 4,000-digit integers.
        payload = "{" + ",".join('"field%d":[' % i + ",".join(["7"*4000]*3) + "]" for i in range(5)) + "}"
        uploads.put(session, "large.json", encode(payload))
        prompt = uploads.inject(session, {"role":"user","content":"summary"}, ["large.json"], True)["content"]
        assert len(prompt.encode()) < 3000 and "field4" in prompt and "../uploads/large.json" in prompt

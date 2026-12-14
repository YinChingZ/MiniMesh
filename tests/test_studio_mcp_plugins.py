"""Studio's shipped MCP plugins, including subprocess and HTTP boundaries."""
import gzip
import uuid
import io
import json
import socket
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from email.message import Message
from threading import Thread
from unittest.mock import MagicMock, Mock
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import pytest

from minimesh.studio.engine import Supervisor
from minimesh.studio.mcp_client import Bridge
from minimesh.studio.mcp_servers import local_memory, stdio, web_research as web
from minimesh.studio.presets import ROOT
from minimesh.studio.server import Gateway


def discovered(bridge):
    deadline = time.monotonic() + 4
    while any(row["state"] == "connecting" for row in bridge.status()["servers"].values()):
        assert time.monotonic() < deadline
        time.sleep(.01)


def config_path(tmp_path, servers):
    path = tmp_path / "studio_mcp.json"
    path.write_text(json.dumps({"servers": servers}))
    return path


def configured(tmp_path):
    servers = json.loads((ROOT / "configs/studio_mcp.json").read_text())["servers"]
    servers["local_memory"]["env"] = {"MINIMESH_MEMORY_DB": str(tmp_path / "db" / "notes.db")}
    if socket.gethostname().split(".")[0] != "mini01":
        # Exercise coordinator behavior on CI without weakening the production guard.
        servers["local_memory"]["args"] = ["-EsSBuc",
            "import socket,runpy;socket.gethostname=lambda:'mini01';"
            "runpy.run_module('minimesh.studio.mcp_servers.local_memory',run_name='__main__')"]
    return config_path(tmp_path, servers)


@pytest.mark.parametrize("url", ["http://127.0.0.1", "http://192.0.2.101", "https://172.30.0.1",
    "http://localhost", "file:///etc/hosts", "http://[::1]", "http://224.0.0.1", "http://169.254.1.2"])
def test_non_public_webpage_never_connects(monkeypatch, url):
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("socket opened"))
    with pytest.raises(ValueError):
        web.fetch_webpage(url)


def addr(ip, port):
    return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))


def test_entire_dns_answer_checked(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [addr("1.1.1.1", 80), addr("10.0.0.1", 80)])
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("socket opened"))
    with pytest.raises(ValueError, match="non-public"):
        web.fetch_webpage("http://public.example")


@pytest.fixture
def transport(monkeypatch):
    conn = MagicMock()
    response = conn.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.headers = Message()
    response.headers["Content-Type"] = "text/html; charset=utf-8"
    monkeypatch.setattr(web.http.client, "HTTPConnection", Mock(return_value=conn))
    resolve = Mock(return_value=[addr("1.1.1.1", 80)])
    dial = Mock()
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(web, "getproxies_environment", lambda: {})
    return conn, response, resolve, dial


def test_stripping_limits_and_pinned_connection(transport):
    _, response, resolve, dial = transport
    response.read.return_value = b"""<title>Test &amp; News</title><style>x</style>
    <p>Vis<b>ib</b>le   text</p><svg><title>bad</title></svg><noscript>bad</noscript><script>bad</script><p>end</p>"""
    url = "http://example.org/story"
    assert web.fetch_webpage(url, 12) == dict(url=url, title="Test & News", text="Visible text", truncated=True)
    resolve.assert_called_once_with("example.org", 80, type=socket.SOCK_STREAM)
    dial.assert_called_once_with(("1.1.1.1", 80), 8)


def test_redirect_target_checked_before_socket(transport):
    _, response, resolve, dial = transport
    response.status = 302
    response.getheader.return_value = "http://internal.example/"
    resolve.side_effect = [[addr("1.1.1.1", 80)], [addr("192.0.2.101", 80)]]
    with pytest.raises(ValueError, match="non-public"):
        web.fetch_webpage("http://public.example")
    assert dial.call_count == 1


@pytest.mark.parametrize("article", ["Main story. " * 12, "Short."])
def test_gzip_prefers_substantial_article_else_visible_body(transport, article):
    conn, response, _, _ = transport
    page = ("<title>Paper</title><body><nav>skip</nav><p>Intro.</p><main><article>" + article +
            "</article></main><aside>skip</aside><footer>skip</footer><p>End.</p></body>")
    response.headers["Content-Encoding"] = "gzip"
    response.read.return_value = gzip.compress(page.encode())
    result = web.fetch_webpage("http://public.example/p")
    assert result["text"] == (article.strip() if len(article) >= 80 else "Intro. Short. End.")
    assert result["title"] == "Paper" and not result["truncated"]
    assert conn.request.call_args.kwargs["headers"]["Accept-Encoding"] == "gzip"


def test_gzip_inflation_is_bounded(monkeypatch, transport):
    _, response, _, _ = transport
    monkeypatch.setattr(web, "MAX_BYTES", 120)
    response.headers["Content-Encoding"] = "gzip"
    response.read.return_value = gzip.compress(b"x" * 20000)
    result = web.fetch_webpage("http://public.example/")
    assert result["text"] == "x" * 120 and result["truncated"]


def test_fake_ip_host_uses_verified_upstream_on_each_redirect(monkeypatch, transport):
    conn, response, resolve, dial = transport
    monkeypatch.setenv("MINIMESH_ALLOW_FAKE_IP", "1")
    resolve.side_effect = [[addr("192.0.2.5", 80)], [addr("192.0.2.62", 80)]]
    public = {"time.is": "1.1.1.1", "www.time.is": "8.8.8.8"}
    def lookup(endpoint, params, *, accept):
        assert endpoint == "https://1.1.1.1/dns-query" and accept == "application/dns-json"
        records = [{"type": 1, "data": public[params["name"]]}] if params["type"] == "A" else []
        return json.dumps({"Status": 0, "Answer": records}).encode()
    monkeypatch.setattr(web, "api_request", lookup)
    redirect = MagicMock(status=302)
    redirect.getheader.return_value = "http://www.time.is/today"
    conn.getresponse.return_value.__enter__.side_effect = [redirect, response]
    response.read.return_value = b"<title>Time</title><p>OK</p>"
    assert web.fetch_webpage("http://Time.Is./") == {
        "url": "http://www.time.is/today", "title": "Time", "text": "OK", "truncated": False}
    assert [c.args[0] for c in dial.call_args_list] == [("1.1.1.1", 80), ("8.8.8.8", 80)]


@pytest.mark.parametrize("host", ["192.0.2.5", "192.0.2.62", "127.0.0.1", "192.0.2.101",
    "172.30.0.1", "192.168.1.2", "169.254.1.2", "[::1]", "[fc00::1]", "[fe80::1]",
    "localhost", "some.localhost", "mini01.LOCAL.", "host.internal", "mini06", "bad_.org", "127.1", "[v1.foo.org]"])
def test_fake_ip_flag_never_allows_local_or_invalid_hosts(monkeypatch, transport, host):
    _, _, resolve, dial = transport
    resolve.return_value = [addr("192.0.2.5", 80)]
    monkeypatch.setenv("MINIMESH_ALLOW_FAKE_IP", "1")
    monkeypatch.setattr(web, "api_request", lambda *a, **kw: pytest.fail("unexpected DNS verification"))
    with pytest.raises(ValueError):
        web.fetch_webpage("http://" + host + "/")
    resolve.assert_not_called()
    dial.assert_not_called()


@pytest.mark.parametrize("flag,ips", [
    ("0", ["192.0.2.5"]), ("1", ["192.0.2.5", "192.0.2.101"]), ("1", ["172.30.0.1"]),
    ("1", ["127.0.0.1"]), ("1", ["fc00::1"]), ("1", ["fe80::1"])])
def test_fake_ip_exception_checks_every_resolved_address(monkeypatch, transport, flag, ips):
    _, _, resolve, dial = transport
    monkeypatch.setenv("MINIMESH_ALLOW_FAKE_IP", flag)
    resolve.return_value = [addr(ip, 80) for ip in ips]
    monkeypatch.setattr(web, "api_request", lambda *a, **kw: pytest.fail("unexpected DNS verification"))
    with pytest.raises(ValueError, match="non-public"):
        web.fetch_webpage("http://time.is/")
    dial.assert_not_called()


def test_fake_ip_rejects_non_public_upstream_on_redirect(monkeypatch, transport):
    _, response, resolve, dial = transport
    monkeypatch.setenv("MINIMESH_ALLOW_FAKE_IP", "1")
    resolve.side_effect = [[addr("1.1.1.1", 80)], [addr("192.0.2.5", 80)]]
    response.status = 302
    response.getheader.return_value = "http://next.domain.org/"
    replies = Mock(side_effect=[b'{"Status":0,"Answer":[{"type":1,"data":"8.8.8.8"}]}',
                                b'{"Status":0,"Answer":[{"type":28,"data":"fc00::1"}]}'])
    monkeypatch.setattr(web, "api_request", replies)
    with pytest.raises(ValueError, match="non-public"):
        web.fetch_webpage("http://time.is/")
    dial.assert_called_once_with(("1.1.1.1", 80), 8)


def test_proxy_tunnels_to_checked_ip_with_original_tls_name(monkeypatch, transport):
    conn, response, _, dial = transport
    response.read.return_value = b"<p>OK</p>"
    monkeypatch.setattr(web, "getproxies_environment", lambda: {"https": "http://proxy.example:8123"})
    ctx = MagicMock()
    monkeypatch.setattr(web.ssl, "create_default_context", lambda: ctx)
    assert web.fetch_webpage("https://example.org/path")["text"] == "OK"
    assert (conn.host, conn.port) == ("proxy.example", 8123)
    conn.set_tunnel.assert_called_once_with("1.1.1.1", 443, headers={})
    assert ctx.wrap_socket.call_args.kwargs["server_hostname"] == "example.org"
    dial.assert_not_called()


def mock_service(monkeypatch, body):
    opener = Mock()
    opener.open.return_value = io.BytesIO(body)
    monkeypatch.setattr(web, "build_opener", lambda *handlers: opener)
    return opener


def test_atom_and_encoded_query(monkeypatch):
    opener = mock_service(monkeypatch, b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>p/1</id><title>A  Paper</title><author><name>A B</name></author><author><name>C</name></author>
    <published>2026-05-02</published><summary>First\n study</summary><link rel="alternate" href="https://arxiv.org/abs/1"/>
    </entry></feed>""")
    assert web.search_arxiv("decoding & GPUs", 20) == [dict(id="p/1", title="A Paper", authors=["A B","C"],
        published="2026-05-02", summary="First study", url="https://arxiv.org/abs/1")]
    url = urlsplit(opener.open.call_args.args[0].full_url)
    assert url.hostname == "export.arxiv.org"
    assert parse_qs(url.query)["search_query"] == ["all:decoding & GPUs"]
    assert parse_qs(url.query)["max_results"] == ["10"]


def test_wikipedia_extracts_and_lang(monkeypatch):
    pages = [dict(title="苹果", extract=" A  fruit ", fullurl="https://zh.wikipedia.org/wiki/A", index=1)]
    opener = mock_service(monkeypatch, json.dumps({"query": {"pages": pages}}).encode())
    assert web.search_wikipedia("苹果", "zh", 0) == [dict(title="苹果", snippet="A fruit", url=pages[0]["fullurl"])]
    url = urlsplit(opener.open.call_args.args[0].full_url)
    assert url.hostname == "zh.wikipedia.org" and parse_qs(url.query)["gsrlimit"] == ["1"]
    with pytest.raises(ValueError, match="lang"):
        web.search_wikipedia("x", "fr")


RSS = b"""<rss xmlns:News="urn:news"><channel><item><title>A story</title>
<link>https://example.org/story</link><description>&lt;b&gt;Latest&lt;/b&gt; news</description>
<News:Source>Publisher</News:Source><pubDate>Fri, 27 Nov 2026 06:00:00 GMT</pubDate></item></channel></rss>"""


def test_bing_web_rss_language_and_result_limit(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    opener = mock_service(monkeypatch, RSS.replace(b"A story", "深圳 story".encode()))
    out = web.search_web(" 深圳 ", max_results=0)
    assert out == dict(engine="bing_rss", query="深圳", results=[
        dict(title="深圳 story", url="https://example.org/story", snippet="Latest news")])
    parts = urlsplit(opener.open.call_args.args[0].full_url)
    assert parts.hostname == "www.bing.com"
    assert parse_qs(parts.query) == {"q": ["深圳"], "format": ["rss"], "setlang": ["zh-hans"]}


@pytest.mark.parametrize("first", [TimeoutError(), b"<rss/>", b"not xml", RSS])
def test_duck_html_fallback_decodes_target(monkeypatch, first):
    for var in ("TAVILY_API_KEY", "BRAVE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    html = b"""<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.org%2Fa%3Fx%3D2">A &amp; B</a>
    <a class="result__snippet">A <b>useful</b> snippet.</a>"""
    request = Mock(side_effect=[first, html])
    monkeypatch.setattr(web, "api_request", request)
    out = web.search_web("Ada Lovelace")
    assert out["engine"] == "duckduckgo"
    assert out["results"] == [dict(title="A & B", url="https://example.org/a?x=2", snippet="A useful snippet.")]
    assert parse_qs(request.call_args.kwargs["data"].decode())["q"] == ["Ada Lovelace"]


@pytest.mark.parametrize("engine", ["tavily", "brave"])
def test_optional_web_api_priority_and_clamp(monkeypatch, engine):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    brave, tavily = uuid.uuid4().hex, uuid.uuid4().hex
    monkeypatch.setenv("BRAVE_API_KEY", brave)
    row = dict(title="Page", url="https://example.org/", description="Brave", content="Tavily")
    if engine == "tavily":
        monkeypatch.setenv("TAVILY_API_KEY", tavily)
    doc = {"results": [row] * 10} if engine == "tavily" else {"web": {"results": [row] * 10}}
    opener = mock_service(monkeypatch, json.dumps(doc).encode())
    out = web.search_web("sample", max_results=99)
    req = opener.open.call_args.args[0]
    assert out["engine"] == engine and len(out["results"]) == 8
    assert out["results"][0]["snippet"] == engine.title()
    if engine == "tavily":
        assert req.get_method() == "POST" and json.loads(req.data)["max_results"] == 8
        assert req.get_header("Authorization") == "Bearer " + tavily
    else:
        assert req.get_header("X-subscription-token") == brave and parse_qs(urlsplit(req.full_url).query)["count"] == ["8"]


def test_keyed_api_failure_reaches_public_fallback(monkeypatch):
    sentinel = uuid.uuid4().hex
    monkeypatch.setenv("TAVILY_API_KEY", sentinel)
    request = Mock(side_effect=[OSError(), RSS])
    monkeypatch.setattr(web, "api_request", request)
    assert web.search_web("news")["engine"] == "bing_rss"
    assert "headers" not in request.call_args.kwargs
    request.side_effect = [OSError(sentinel), b"<rss/>", b"<html/>"]
    out = web.search_web("sample")
    assert not out["results"] and "Search unavailable" in out["error"] and sentinel not in out["error"]


@pytest.mark.parametrize("fallback", [True, False])
def test_news_rss_primary_and_fallback(monkeypatch, fallback):
    google = RSS.replace(b"News:Source", b"source")
    request = Mock(side_effect=[b"<rss/>", RSS] if fallback else [google])
    monkeypatch.setattr(web, "api_request", request)
    result = web.search_news("深圳新闻")
    assert result["engine"] == ("bing_news" if fallback else "google_news")
    assert result["results"] == [dict(title="A story", url="https://example.org/story", snippet="Latest news",
                                      source="Publisher", published="Fri, 27 Nov 2026 06:00:00 GMT")]
    assert request.call_args_list[0].args == ("https://news.google.com/rss/search", {
        "q": "深圳新闻", "hl": "zh-CN", "gl": "CN", "ceid": "CN:zh-Hans"})


def test_github_search_request_and_result(monkeypatch):
    item = dict(full_name="org/repo", description=None, stargazers_count=42, language="Python",
                updated_at="2026-11-26T00:00:00Z", html_url="https://github.com/org/repo")
    value = uuid.uuid4().hex
    monkeypatch.setenv("GITHUB_TOKEN", value)
    opener = mock_service(monkeypatch, json.dumps({"items": [item]}).encode())
    assert web.search_github("mlx", 30) == dict(query="mlx", results=[dict(full_name="org/repo", description=None,
        stars=42, language="Python", updated_at=item["updated_at"], url=item["html_url"])])
    req = opener.open.call_args.args[0]
    assert parse_qs(urlsplit(req.full_url).query) == {"q": ["mlx"], "sort": ["stars"], "order": ["desc"], "per_page": ["8"]}
    assert req.get_header("User-agent") == "MiniMesh-Studio" and req.get_header("Authorization") == "Bearer " + value


def test_news_takes_latest_dated_entries_before_applying_limit(monkeypatch):
    item = RSS[RSS.index(b"<item>"):RSS.index(b"</item>") + 7]
    date = b"Fri, 27 Nov 2026 06:00:00 GMT"
    old = item.replace(date, b"Tue, 23 Jun 2020 06:00:00 GMT")
    undated = item.replace(date, b"not known")
    mock_service(monkeypatch, RSS.replace(item, old + undated + item))
    latest, = web.search_news("MLX", max_results=1)["results"]
    assert latest["published"] == date.decode()


@pytest.mark.parametrize("exc", [TimeoutError("timed out"), OSError("offline")])
def test_error_is_a_tool_result_and_server_survives(monkeypatch, exc):
    monkeypatch.setattr(web, "api_request", Mock(side_effect=exc))
    frames = [dict(id=1, method="initialize"), dict(method="notifications/initialized"),
              dict(id=2, method="tools/call", params=dict(name="search_arxiv", arguments={"query": "test"})),
              dict(id=3, method="ping")]
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(dict(jsonrpc="2.0", **f)) + "\n" for f in frames)))
    monkeypatch.setattr(sys, "stdout", output)
    stdio.serve("web_research", [stdio.tool(web.search_arxiv, "", {})])
    _, failed, ping = [json.loads(line)["result"] for line in output.getvalue().splitlines()]
    assert failed["isError"] and str(exc) in failed["content"][0]["text"] and ping == {}


def test_memory_across_subprocess_restarts(tmp_path):
    path = configured(tmp_path)
    @contextmanager
    def restart():
        with closing(Bridge(path)) as bridge:
            discovered(bridge)
            def call(name, **args):
                data = bridge.call("mcp__local_memory__" + name, args)
                assert "error" not in data, data
                return json.loads(data["text"])
            yield call
    with restart() as call:
        created = call("remember_note", title="Cache study", content="checkpoint prefill", tags="gpu, studio")
    with restart() as call:
        assert call("search_memory", query="checkpoint", tag="studio") == [{**created, "content": "checkpoint prefill"}]
        assert call("list_memory") == [created]
    with restart() as call:
        assert call("delete_note", note_id=created["id"])["deleted"]
    with restart() as call:
        assert not call("list_memory") and not call("search_memory", query="checkpoint")



def test_full_length_note_remains_json_through_bridge(tmp_path):
    with closing(Bridge(configured(tmp_path))) as bridge:
        discovered(bridge)
        text = "记录" * 4000
        saved = bridge.call("mcp__local_memory__remember_note", {"title": "Boundary", "content": text})
        assert "error" not in saved
        result = bridge.call("mcp__local_memory__search_memory", {"query": "Boundary"})
        assert json.loads(result["text"])[0]["content"] == text


def test_oversized_result_keeps_protocol_alive(monkeypatch):
    def oversized():
        return "x" * (1024 * 1024)
    frames = [{"method": "notifications/initialized"}, {"id": 1, "method": "tools/call",
              "params": {"name": "oversized"}}, {"id": 2, "method": "ping"}]
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(dict(jsonrpc="2.0", **f)) + "\n" for f in frames)))
    monkeypatch.setattr(sys, "stdout", output)
    stdio.serve("size_test", [stdio.tool(oversized, "", {})])
    failed, ping = [json.loads(line)["result"] for line in output.getvalue().splitlines()]
    assert failed["isError"] and "fewer" in failed["content"][0]["text"] and ping == {}


def test_memory_like_and_index_rebuild(tmp_path):
    class WithoutFTS(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith("CREATE VIRTUAL"):
                raise sqlite3.OperationalError("no such module: fts5")
            return super().execute(sql, *args)
    path = tmp_path / "fallback.db"
    with closing(sqlite3.connect(path, factory=WithoutFTS)) as db:
        memory = local_memory.Memory(db)
        row = memory.remember_note("draft_run", "x" * 9000, "project")
        assert not memory.fts
        found, = memory.search_memory("draft_run", "project")
        assert len(found["content"]) == 8000 and found["id"] == row["id"]
        assert not memory.search_memory("draft", "proj")
    with closing(sqlite3.connect(path)) as db:
        assert local_memory.Memory(db).search_memory("draft")[0]["id"] == row["id"]


def test_non_coordinator_does_not_create_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "mini06.local")
    monkeypatch.setenv("MINIMESH_MEMORY_DB", str(tmp_path / "new" / "memory.db"))
    with pytest.raises(SystemExit, match="mini01"):
        local_memory.main()
    assert not list(tmp_path.iterdir())


def test_child_env_merges_and_invalid_env_is_reported(tmp_path, monkeypatch):
    code = """import json,os,sys
for line in sys.stdin:
 r=json.loads(line)
 if 'id' not in r: continue
 if r['method']=='initialize': result={'capabilities':{'tools':{}},'protocolVersion':'2025-06-18'}
 else: result={'tools':[{'name':os.environ['MCP_PARENT']+os.environ['MCP_OVERRIDE'],'inputSchema':{}}]}
 print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':result}),flush=True)
"""
    monkeypatch.setenv("MCP_PARENT", "parent")
    monkeypatch.setenv("MCP_OVERRIDE", "original")
    base = {"command": "{python}", "args": ["-IBuc", code]}
    path = config_path(tmp_path, {"ok": {**base, "env": {"MCP_OVERRIDE": "child"}},
                                  "bad": {**base, "env": {"NOPE": 4}}})
    with closing(Bridge(path)) as bridge:
        discovered(bridge)
        assert set(bridge.tools()) == {"mcp__ok__parentchild"}
        assert "env" in bridge.status()["servers"]["bad"]["error"]
        assert local_memory.os.environ["MCP_OVERRIDE"] == "original"


def test_http_shipped_mcp_inventory(tmp_path):
    engine = Supervisor(monitor=False)
    with closing(engine), Gateway(("127.0.0.1", 0), engine, mcp_config=configured(tmp_path)) as gateway:
        thread = Thread(target=gateway.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        try:
            discovered(gateway.mcp)
            with urlopen("http://%s:%d/api/mcp/status" % gateway.server_address, timeout=3) as response:
                servers = json.load(response)["servers"]
            assert {k: len(v["tools"]) for k,v in servers.items()} == {"repo_docs":2, "web_research":6, "local_memory":4}
            assert all(s["state"] == "ready" for s in servers.values())
        finally:
            gateway.shutdown()
            thread.join()

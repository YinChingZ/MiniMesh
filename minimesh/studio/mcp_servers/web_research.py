"""Public web research for Studio. The address checked is the address dialled."""
import base64
import gzip
import http.client
import io
import ipaddress
import json
import os
import re
import signal
import socket
import ssl
from contextlib import closing
from email.utils import parsedate_to_datetime
from functools import partial
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, unquote
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request, build_opener,
                            getproxies_environment, proxy_bypass_environment)
from xml.etree import ElementTree

from .stdio import bounded, serve, tool

FAKE_IP_POOL = ipaddress.ip_network(os.environ.get("MINIMESH_FAKE_IP_POOL", "192.0.2.0/26"))
DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
LOCAL_SUFFIXES = ("localhost", "local", "internal", "lan", "localdomain", "home", "arpa")
TIMEOUT = 8
MAX_BYTES = 1024 * 1024
HEADERS = {"User-Agent": "MiniMesh-Studio/1.0 (research client)", "Accept-Encoding": "identity"}
ATOM = "{http://www.w3.org/2005/Atom}"


def clean(value):
    return " ".join(value.split())


class PageText(HTMLParser):
    hidden_tags = {"script", "style", "noscript", "svg", "template", "nav", "footer", "aside"}
    blocks = {"p", "div", "li", "section", "article", "br", "hr", "td", "tr",
              "h1", "h2", "h3", "h4", "h5", "h6", "pre", "header", "footer", "title"}

    def __init__(self):
        super().__init__()
        self.hidden = []
        self.in_title = False
        self.title = []
        self.body = []
        self.article = []
        self.article_depth = 0

    def append_text(self, data):
        self.body.append(data)
        if self.article_depth:
            self.article.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden_tags:
            self.hidden.append(tag)
        elif not self.hidden:
            if tag == "title":
                self.in_title = True
            if tag in ("main", "article"):
                self.article_depth += 1
            if tag in self.blocks or tag == "main":
                self.append_text(" ")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
        elif tag == "title":
            self.in_title = False
        else:
            if tag in self.blocks or tag == "main":
                self.append_text(" ")
            if tag in ("main", "article") and self.article_depth:
                self.article_depth -= 1

    def handle_data(self, data):
        if not self.hidden:
            if self.in_title:
                self.title.append(data)
            else:
                self.append_text(data)


def search_query(query):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonempty text")
    return query.strip()


class FixedEndpoint(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def api_request(endpoint, params=None, *, accept="*/*", headers=None, data=None, timeout=TIMEOUT):
    url = endpoint + ("?" + urlencode(params) if params else "")
    req = Request(url, data=data, headers={**HEADERS, "Accept": accept, **(headers or {})})
    opener = build_opener(ProxyHandler(getproxies_environment()), FixedEndpoint())
    with opener.open(req, timeout=timeout) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Research service response too large")
    return data


def search_arxiv(query, max_results=5):
    count = bounded(max_results, "max_results", 1, 10)
    term = search_query(query)
    data = api_request("https://export.arxiv.org/api/query", {
        "search_query": term if re.search(r"\b(?:all|ti|au|abs|cat|id):", term) else "all:" + term,
        "max_results": count, "sortBy": "submittedDate", "sortOrder": "descending"})
    papers = []
    for entry in ElementTree.fromstring(data).findall(ATOM + "entry")[:count]:
        ident = entry.findtext(ATOM + "id", "")
        if ident.startswith("http://arxiv.org/api/errors"):
            raise ValueError(clean(entry.findtext(ATOM + "summary", "arXiv query failed")))
        url = next((link.get("href") for link in entry.findall(ATOM + "link")
                    if link.get("rel") == "alternate"), ident)
        papers.append(dict(id=ident, title=clean(entry.findtext(ATOM + "title", "")),
                           authors=[clean(a.text or "") for a in entry.findall(ATOM + "author/" + ATOM + "name")],
                           published=entry.findtext(ATOM + "published", ""),
                           url=url, summary=clean(entry.findtext(ATOM + "summary", ""))))
    return papers


def search_wikipedia(query, lang="en", max_results=4):
    if lang not in ("en", "zh"):
        raise ValueError("lang must be en or zh")
    count = bounded(max_results, "max_results", 1, 10)
    data = json.loads(api_request(f"https://{lang}.wikipedia.org/w/api.php", {
        "action": "query", "generator": "search", "gsrsearch": search_query(query), "gsrlimit": count,
        "prop": "extracts|info", "inprop": "url", "exintro": 1, "explaintext": 1,
        "exsentences": 2, "exlimit": count, "format": "json", "formatversion": 2}))
    if "error" in data:
        raise ValueError(data["error"].get("info", "Wikipedia query failed"))
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda page: page.get("index", 0))
    return [dict(title=p["title"], snippet=clean(p.get("extract", ""))[:500], url=p["fullurl"])
            for p in pages[:count]]


def search_language(term, lang):
    if lang == "auto":
        return "zh" if re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]", term) else "en"
    if lang not in ("zh", "en"):
        raise ValueError("lang must be auto, zh or en")
    return lang


def snippet(html):
    page = PageText()
    page.feed(html)
    page.close()
    return clean("".join(page.body))[:600]


def result_url(value):
    parts = urlsplit(value)
    return bool(parts.scheme in ("http", "https") and parts.hostname and parts.username is None)


def published_time(row):
    try:
        return parsedate_to_datetime(row["published"]).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return float("-inf")


def rss(endpoint, params, *, news=False):
    data = api_request(endpoint, params, timeout=3)
    rows = []
    for item in ElementTree.fromstring(data).findall("channel/item"):
        title = clean(item.findtext("title", ""))
        url = item.findtext("link", "").strip()
        if title and result_url(url):
            row = dict(title=title, url=url, snippet=snippet(item.findtext("description", "")))
            if news:
                row.update(source=clean(item.findtext("{*}source", "") or item.findtext("{*}Source", "")),
                           published=item.findtext("pubDate", ""))
            rows.append(row)
    if news:
        rows.sort(key=published_time, reverse=True)
    return rows


def bing_web(term, lang):
    rows = rss("https://www.bing.com/search", {
        "q": term, "format": "rss", "setlang": "zh-hans" if lang == "zh" else "en-us"})
    # Bing can serve unrelated feeds with HTTP 200. Try the fallback if even
    # the best item lacks basic query overlap. Han bigrams need no tokenizer.
    words = set(re.findall(r"[a-z0-9]+", term.casefold()))
    words.update(re.findall(r"(?=([\u3400-\u9fff]{2}))", term))
    for row in rows:
        text = (row["title"] + " " + row["snippet"] + " " + row["url"]).casefold()
        if sum(word in text for word in words) >= min(2, len(words)):
            return rows
    return []


class DuckResults(HTMLParser):
    """Collect the linked title and snippet, including nested highlighting."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.field = self.end_tag = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self.row = None
            url = urljoin("https://html.duckduckgo.com/", attrs.get("href") or "")
            parts = urlsplit(url)
            if parts.hostname in ("duckduckgo.com", "html.duckduckgo.com") and parts.path.rstrip("/") == "/l":
                url = parse_qs(parts.query).get("uddg", [""])[0]
            if result_url(url) and attrs.get("href"):
                self.row = dict(title="", url=url, snippet="")
                self.rows.append(self.row)
            self.field, self.end_tag = "title", tag
        elif "result__snippet" in classes:
            self.field, self.end_tag = "snippet", tag

    def handle_endtag(self, tag):
        if tag == self.end_tag:
            self.field = self.end_tag = None

    def handle_data(self, data):
        if self.row is not None and self.field:
            self.row[self.field] += data


def duck_search(term, lang):
    form = urlencode({"q": term, "kl": "cn-zh" if lang == "zh" else "us-en"})
    data = api_request("https://html.duckduckgo.com/html/", data=form.encode(), timeout=3)
    parser = DuckResults()
    parser.feed(data.decode("utf-8", "replace"))
    parser.close()
    return [dict(title=clean(row["title"]), url=row["url"], snippet=clean(row["snippet"])[:600])
            for row in parser.rows if row["title"].strip()]


def keyed_web(engine, term, lang, count, key):
    if engine == "tavily":
        raw = api_request("https://api.tavily.com/search", headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json"},
            data=json.dumps({"query": term, "max_results": count}).encode(), timeout=2)
        items = json.loads(raw)["results"]
        field = "content"
    else:
        raw = api_request("https://api.search.brave.com/res/v1/web/search", {
            "q": term, "search_lang": "zh-hans" if lang == "zh" else "en", "count": count},
            headers={"X-Subscription-Token": key}, timeout=2)
        items = json.loads(raw)["web"]["results"]
        field = "description"
    return [dict(title=snippet(row["title"]), url=row["url"], snippet=snippet(row.get(field) or ""))
            for row in items if row.get("title") and result_url(row.get("url", ""))]


def first_results(term, count, engines):
    notes = []
    for engine, search in engines:
        try:
            rows = search()
        except ResearchDeadline as exc:
            notes.append(str(exc))
            break
        except (OSError, http.client.HTTPException, ValueError, ElementTree.ParseError,
                TypeError, KeyError, AttributeError) as exc:
            # Keep credentials and upstream response bodies out of observations.
            notes.append(f"{engine}: {type(exc).__name__}")
        else:
            if rows:
                return dict(engine=engine, query=term, results=rows[:count])
            notes.append(f"{engine}: no results")
    return dict(engine=None, query=term, results=[], error="Search unavailable. " + ", ".join(notes))


def search_web(query, lang="auto", max_results=5):
    term = search_query(query)
    count = bounded(max_results, "max_results", 1, 8)
    lang = search_language(term, lang)
    engines = []
    for engine, variable in (("tavily", "TAVILY_API_KEY"), ("brave", "BRAVE_API_KEY")):
        if key := os.environ.get(variable):
            engines.append((engine, partial(keyed_web, engine, term, lang, count, key)))
            break
    engines.extend([
        ("bing_rss", lambda: bing_web(term, lang)),
        ("duckduckgo", lambda: duck_search(term, lang)),
    ])
    return first_results(term, count, engines)


def search_news(query, lang="auto", max_results=5):
    term = search_query(query)
    count = bounded(max_results, "max_results", 1, 8)
    lang = search_language(term, lang)
    region = (dict(hl="zh-CN", gl="CN", ceid="CN:zh-Hans") if lang == "zh" else
              dict(hl="en-US", gl="US", ceid="US:en"))
    return first_results(term, count, [
        ("google_news", lambda: rss("https://news.google.com/rss/search", {"q": term, **region}, news=True)),
        ("bing_news", lambda: rss("https://www.bing.com/news/search", {
            "q": term, "format": "rss", "setlang": region["hl"]}, news=True)),
    ])


def search_github(query, max_results=5):
    term = search_query(query)
    count = bounded(max_results, "max_results", 1, 8)
    headers = {"User-Agent": "MiniMesh-Studio"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    data = api_request("https://api.github.com/search/repositories", {
        "q": term, "sort": "stars", "order": "desc", "per_page": count},
        accept="application/vnd.github+json", headers=headers)
    rows = [dict(full_name=r["full_name"], description=r["description"], stars=r["stargazers_count"],
                 language=r["language"], updated_at=r["updated_at"], url=r["html_url"])
            for r in json.loads(data)["items"][:count]]
    return dict(query=term, results=rows)


def require_public(ip):
    if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip, "scope_id", None):
        raise ValueError("Blocked non-public webpage address")
    return ip


def public_dns_addresses(host):
    # A synthetic address identifies a proxy mapping, not its upstream. Use a
    # fixed TLS-authenticated public resolver, then dial only a checked address.
    addresses = []
    for rrtype, code in (("A", 1), ("AAAA", 28)):
        reply = json.loads(api_request("https://1.1.1.1/dns-query", {"name": host, "type": rrtype},
                                       accept="application/dns-json"))
        if reply.get("Status") != 0 or reply.get("TC"):
            raise ValueError("Could not verify a public DNS answer for the Fake-IP host")
        for record in reply.get("Answer", []):
            if record.get("type") == code:
                addresses.append(require_public(ipaddress.ip_address(record["data"])))
    if not addresses:
        raise ValueError("No verified public addresses for the Fake-IP host")
    return addresses


def public_target(url):
    if not isinstance(url, str) or re.search(r"[\x00-\x20\x7f\\]", url):
        raise ValueError("Invalid webpage URL")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Expected a public http or https URL without credentials")
    host = parts.hostname.encode("idna").decode("ascii").lower().removesuffix(".")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
        labels = host.split(".")
        if (parts.netloc.startswith("[") or len(host) > 253 or len(labels) < 2
                or not all(DNS_LABEL.fullmatch(label) for label in labels)
                or not (labels[-1].isalpha() or labels[-1].startswith("xn--"))
                or labels[-1] in LOCAL_SUFFIXES):
            raise ValueError("Expected a public domain name or a public IP address")
    else:
        require_public(literal)
    port = parts.port if parts.port is not None else (443 if parts.scheme == "https" else 80)
    addresses = [ipaddress.ip_address(row[4][0]) for row in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if not addresses:
        raise ValueError("No addresses for webpage host")
    allow_fake = literal is None and os.environ.get("MINIMESH_ALLOW_FAKE_IP") == "1"
    synthetic = False
    for ip in addresses:
        if allow_fake and ip in FAKE_IP_POOL:
            synthetic = True
        else:
            require_public(ip)
    if synthetic:
        addresses = public_dns_addresses(host)
    return parts, host, port, str(addresses[0])


def authority(host, port):
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def get_page(url):
    # Pin each hop. A trusted operator proxy may be local, but its
    # CONNECT destination is always numeric; TLS still verifies the URL hostname.
    parts, host, port, ip = public_target(url)
    proxies = getproxies_environment()
    proxy = proxies.get(parts.scheme) if not proxy_bypass_environment(host, proxies) else None
    conn = http.client.HTTPConnection(host, port, timeout=TIMEOUT)
    with closing(conn):
        if proxy:
            address = urlsplit(proxy if "://" in proxy else "http://" + proxy)
            if address.scheme != "http" or not address.hostname:
                raise ValueError("fetch_webpage requires an HTTP CONNECT proxy URL")
            headers = {}
            if address.username is not None:
                credentials = unquote(address.username) + ":" + unquote(address.password or "")
                headers["Proxy-Authorization"] = "Basic " + base64.b64encode(credentials.encode()).decode()
            conn.host, conn.port = address.hostname, address.port or 80
            conn.set_tunnel(ip, port, headers=headers)
            conn.connect()
        else:
            conn.sock = socket.create_connection((ip, port), TIMEOUT)
        if parts.scheme == "https":
            conn.sock = ssl.create_default_context().wrap_socket(conn.sock, server_hostname=host)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        conn.request("GET", path, headers={**HEADERS, "Accept-Encoding": "gzip", "Host": authority(host, port)})
        with conn.getresponse() as response:
            if response.status in (301, 302, 303, 307, 308):
                target = response.getheader("Location")
                if not target:
                    raise ValueError("Redirect without a Location")
                return target, None, None
            if not 200 <= response.status < 300:
                raise ValueError(f"Webpage returned HTTP {response.status}")
            mime = response.headers.get_content_type()
            if mime not in ("text/html", "text/plain", "application/xhtml+xml"):
                raise ValueError("Expected an HTML or plain text webpage")
            data = response.read(MAX_BYTES + 1)
            if response.headers.get("Content-Encoding", "").lower().strip() == "gzip":
                if len(data) > MAX_BYTES:
                    raise ValueError("Compressed webpage exceeds the download limit")
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                    data = stream.read(MAX_BYTES + 1)
            clipped = len(data) > MAX_BYTES
            raw = data[:MAX_BYTES].decode(response.headers.get_content_charset() or "utf-8", "replace")
            page = PageText()
            if mime == "text/plain":
                page.body.append(raw)
            else:
                page.feed(raw)
                page.close()
            return None, page, clipped


def fetch_webpage(url, max_chars=5000):
    limit = bounded(max_chars, "max_chars", 1, 32000)
    for _ in range(6):
        location, page, clipped = get_page(url)
        if location is None:
            article = clean("".join(page.article))
            text = article if len(article) >= 80 else clean("".join(page.body))
            return dict(url=url, title=clean("".join(page.title)), text=text[:limit],
                        truncated=clipped or len(text) > limit)
        url = urljoin(url, location)
    raise ValueError("Too many webpage redirects")


class ResearchDeadline(TimeoutError):
    pass


def timed_out(signum, frame):
    raise ResearchDeadline("Research request timed out after 8 seconds")


def timed(fn):
    def run(**args):
        signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
        try:
            return fn(**args)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    run.__name__ = fn.__name__
    return run


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, timed_out)
    query = {"query": {"type": "string"}}
    def results(default, maximum=10):
        return {"type": "integer", "minimum": 1, "maximum": maximum, "default": default}
    search_fields = {**query, "max_results": results(5, 8)}
    language_fields = {**search_fields, "lang": {"type": "string", "enum": ["auto", "en", "zh"], "default": "auto"}}
    serve("web_research", [
        tool(timed(search_web), "Search the web in Chinese or English.", language_fields, ["query"]),
        tool(timed(search_news), "Find recent news articles on a topic.", language_fields, ["query"]),
        tool(timed(search_github), "Find GitHub repositories ranked by stars.", search_fields, ["query"]),
        tool(timed(search_arxiv), "Find recent arXiv papers by query.", {**query, "max_results": results(5)}, ["query"]),
        tool(timed(search_wikipedia), "Search Wikipedia for short article extracts.", {
            **query, "lang": {"type": "string", "enum": ["en", "zh"], "default": "en"},
            "max_results": results(4)}, ["query"]),
        tool(timed(fetch_webpage), "Read visible text from a public HTTP(S) webpage.", {
            "url": {"type": "string"}, "max_chars": {"type": "integer", "default": 5000}}, ["url"])
    ])

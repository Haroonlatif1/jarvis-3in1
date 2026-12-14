"""
JARVIS MCP server - exposes your LOCAL Ollama AI (and a few helper tools) to any
MCP client (n8n, Claude Desktop, Cursor ...) over Streamable HTTP.

Run:        python mcp_server.py
Endpoint:   http://localhost:8765/mcp   (older n8n / SSE clients: http://localhost:8765/sse)
Public:     cloudflared tunnel --url http://localhost:8765

SECURITY: a public tunnel means anyone with the URL could use your laptop's AI.
Set a secret and every request must send   Authorization: Bearer <secret>
    PowerShell:   $env:MCP_API_KEY = "make-up-a-long-random-string"
(If MCP_API_KEY is not set the server runs open - fine for localhost only.)

Tools: ask_ai, web_search, read_webpage, summarize_url, system_status, list_models  +  files in the JARVIS
workspace (create_folder, create_file, read_file, list_files, workspace_info) and computer
control (open_app, open_website, jarvis_command).

Needs:  pip install "mcp[cli]<2" requests psutil uvicorn
"""

import os
import re
import sys
import html
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import requests
from mcp.server.fastmcp import FastMCP

try:  # newer mcp versions reject unknown Host headers (like *.trycloudflare.com)
    from mcp.server.transport_security import TransportSecuritySettings
    _security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
except Exception:  # older versions don't have it
    _security = None

PORT = int(os.environ.get("MCP_PORT", "8765"))          # 8765 so it doesn't clash with the JARVIS backend (8000)
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
API_KEY = os.environ.get("MCP_API_KEY", "")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

_kwargs = dict(host="127.0.0.1", port=PORT)
if _security is not None:
    _kwargs["transport_security"] = _security
mcp = FastMCP("My Local AI", **_kwargs)

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}


def _installed():
    try:
        return [m["name"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=4).json().get("models", [])]
    except Exception:
        return []


def _pick_model(want: str = "") -> str:
    names = _installed()
    want = want or DEFAULT_MODEL
    if not names:
        return want
    for n in names:
        if n == want or n.split(":")[0] == want.split(":")[0]:
            return n
    return names[0]


# ----------------------------------------------------------------------------
@mcp.tool()
def ask_ai(message: str, model: str = "", system: str = "") -> str:
    """Ask the local Ollama AI anything. Optional: model name and a system prompt."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": message}]
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={"model": _pick_model(model), "messages": msgs, "stream": False, "keep_alive": "30m"},
        timeout=300,
    )
    if r.status_code == 404:
        raise RuntimeError(f"Model not found in Ollama. Installed: {_installed()}")
    r.raise_for_status()
    return r.json()["message"]["content"]


@mcp.tool()
def list_models() -> list[str]:
    """List the models installed in the local Ollama."""
    return _installed()


class _DDG(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items, self._cur, self._mode = [], None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "a" and "result__a" in cls:
            href = a.get("href") or ""
            if href.startswith("//"):
                href = "https:" + href
            q = parse_qs(urlparse(href).query)
            self._cur = {"title": "", "snippet": "", "url": q["uddg"][0] if "uddg" in q else href}
            self.items.append(self._cur)
            self._mode = "title"
        elif tag == "a" and "result__snippet" in cls and self._cur is not None:
            self._mode = "snippet"

    def handle_endtag(self, tag):
        if tag == "a":
            self._mode = None

    def handle_data(self, d):
        if self._cur is not None and self._mode:
            self._cur[self._mode] += d


@mcp.tool()
def web_search(query: str, max_results: int = 6) -> list[dict]:
    """Search the web (DuckDuckGo). Returns title, snippet and url for each result."""
    r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=_UA, timeout=10)
    r.raise_for_status()
    p = _DDG()
    p.feed(r.text)
    out = []
    for x in p.items:
        x = {k: " ".join(v.split()) for k, v in x.items()}
        if x["title"] and x["url"].startswith("http"):
            out.append(x)
        if len(out) >= max(1, min(max_results, 10)):
            break
    return out


@mcp.tool()
def read_webpage(url: str, max_chars: int = 4000) -> str:
    """Download a web page and return its readable text (for summarizing)."""
    r = requests.get(url, headers=_UA, timeout=12)
    r.raise_for_status()
    t = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header)\b.*?</\1>", " ", r.text)
    t = html.unescape(re.sub(r"(?s)<[^>]+>", " ", t))
    return " ".join(t.split())[:max_chars]


@mcp.tool()
def summarize_url(url: str, question: str = "Summarize this page in 5 bullet points.") -> str:
    """Read a web page and have the local AI summarize it / answer a question about it."""
    text = read_webpage(url, 6000)
    return ask_ai(f"{question}\n\nPAGE TEXT:\n{text}", system="Answer only from the page text. Be concise.")


@mcp.tool()
def system_status() -> dict:
    """Live CPU, RAM and disk usage of the laptop running this server."""
    import psutil
    vm, du = psutil.virtual_memory(), psutil.disk_usage(os.path.abspath(os.sep))
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.4),
        "ram_percent": vm.percent,
        "ram_used_gb": round(vm.used / 1024 ** 3, 1),
        "ram_total_gb": round(vm.total / 1024 ** 3, 1),
        "disk_percent": du.percent,
        "disk_free_gb": round(du.free / 1024 ** 3),
    }


# ----------------------------------------------------------------------------
# Files (sandboxed to the JARVIS workspace folder) + computer control
# ----------------------------------------------------------------------------
def _workspace() -> str:
    env = os.environ.get("JARVIS_WORKSPACE")
    if env:
        base = env
    else:
        home = os.path.expanduser("~")
        desk = next((d for d in (os.path.join(home, "Desktop"), os.path.join(home, "OneDrive", "Desktop"),
                                 os.path.join(home, "OneDrive - Personal", "Desktop")) if os.path.isdir(d)), home)
        base = os.path.join(desk, "JARVIS_Workspace")
    os.makedirs(base, exist_ok=True)
    return os.path.realpath(base)


def _safe(rel: str) -> str:
    """Resolve a path INSIDE the workspace; refuse anything that escapes it."""
    root = _workspace()
    rel = (rel or "").strip().replace("\\", "/").lstrip("/")
    full = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, full]) != root:
        raise ValueError("Path is outside the JARVIS workspace - not allowed.")
    return full


@mcp.tool()
def workspace_info() -> str:
    """Return the path of the JARVIS workspace folder on the user's laptop, where all files and folders are created."""
    return _workspace()


@mcp.tool()
def create_folder(name: str) -> str:
    """Create a new folder (directory) on the user's laptop, inside the JARVIS workspace.
    Use this whenever the user asks to create, make or add a folder or directory.
    `name` can be a simple name like 'Project X' or a sub-path like 'School/Math'."""
    path = _safe(name)
    existed = os.path.isdir(path)
    os.makedirs(path, exist_ok=True)
    return f"Folder already exists: {path}" if existed else f"Created folder: {path}"


@mcp.tool()
def create_file(path: str, content: str = "") -> str:
    """Create (or overwrite) a text file on the user's laptop inside the JARVIS workspace.
    Use this when the user asks to create, write or save a file or note. `path` like 'notes/todo.txt'."""
    full = _safe(path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} characters to {full}"


@mcp.tool()
def read_file(path: str, max_chars: int = 4000) -> str:
    """Read a text file from the JARVIS workspace on the user's laptop."""
    full = _safe(path)
    if not os.path.isfile(full):
        raise FileNotFoundError(f"No such file in the workspace: {path}")
    with open(full, encoding="utf-8", errors="replace") as f:
        return f.read(max(1, min(max_chars, 20000)))


@mcp.tool()
def list_files(path: str = "") -> list[str]:
    """List the files and folders inside the JARVIS workspace (or a sub-folder of it). Folders end with '/'."""
    full = _safe(path)
    if not os.path.isdir(full):
        raise FileNotFoundError(f"No such folder in the workspace: {path or '(root)'}")
    return sorted(n + ("/" if os.path.isdir(os.path.join(full, n)) else "") for n in os.listdir(full))[:200]


# --- JARVIS instant powers (volume, timers, notes, screenshot, math ...) from backend/powers.py ---
_powers = None


def _get_powers():
    global _powers
    if _powers is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))
        from powers import Powers
        _powers = Powers(_workspace(), notify_cb=lambda m: print(f"[timer] {m}"), stats_fn=None)
    return _powers


@mcp.tool()
def open_app(name: str) -> str:
    """Open a desktop app on the user's Windows laptop. Allowed: notepad, calculator, paint, file explorer,
    task manager, command prompt, terminal, powershell, settings, word, excel, powerpoint, chrome, edge,
    firefox, spotify, vs code, discord, steam, outlook, camera, clock."""
    powers = _get_powers()          # also puts backend/ on sys.path
    from powers import _APPS_WIN
    if name.strip().lower() not in _APPS_WIN:
        return f"'{name}' is not in the allowed app list: {', '.join(sorted(_APPS_WIN))}"
    return powers.handle("open " + name.strip()) or f"Could not open {name}"


@mcp.tool()
def open_website(url: str) -> str:
    """Open a website in the user's default browser on their laptop (http/https only)."""
    if not re.match(r"^https?://", url):
        url = "https://" + url
    import webbrowser
    webbrowser.open(url)
    return f"Opened {url}"


@mcp.tool()
def jarvis_command(text: str) -> str:
    """Run an instant JARVIS voice command on the laptop, e.g. 'set a timer for 5 minutes', 'volume up',
    'mute', 'take a screenshot', 'take a note buy milk', 'what is 15 percent of 240', 'lock the screen'.
    Returns what JARVIS answered, or says the command was not understood."""
    reply = _get_powers().handle(text)
    return reply or "JARVIS did not recognise that as an instant command."


# ----------------------------------------------------------------------------
class _BearerAuth:
    """Pure-ASGI middleware: reject requests without the right Bearer token."""

    def __init__(self, app, key):
        self.app, self.key = app, key

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and self.key:
            auth = dict(scope["headers"]).get(b"authorization", b"").decode()
            if auth != f"Bearer {self.key}":
                body = b'{"error":"unauthorized"}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


if __name__ == "__main__":
    import uvicorn
    print(f"MCP endpoint: http://localhost:{PORT}/mcp   |   auth: {'ON' if API_KEY else 'OFF (set MCP_API_KEY before going public!)'}")
    print(f"Ollama model: {_pick_model()}  (installed: {_installed() or 'cannot reach Ollama'})")
    # Serve BOTH protocols on one port:  /mcp (Streamable HTTP)  and  /sse (older clients, e.g. older n8n)
    app = mcp.streamable_http_app()
    app.router.routes.extend(mcp.sse_app().routes)
    print(f"Also available for older clients (SSE): http://localhost:{PORT}/sse")
    uvicorn.run(_BearerAuth(app, API_KEY), host="127.0.0.1", port=PORT, log_level="warning")
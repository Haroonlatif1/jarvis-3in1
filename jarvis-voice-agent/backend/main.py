"""
Local Voice Agent Backend  —  with Computer Vision + OCR + Web Search
-----------------------------------------------------------------------
Bridges: Browser mic -> Whisper (STT) -> Ollama/Llama 3.2 -> Piper (TTS) -> Browser speaker

The voice/AI pipeline (Whisper, Ollama, Piper) runs 100% offline once models are downloaded.

CHAT HISTORY:
  * If Supabase credentials are set AND reachable -> persistent history, 7-day auto-delete.
  * If Supabase is unset OR unreachable -> the app still boots, keeps an in-memory
    history for this session only, and every other feature keeps working normally.

VISION:
  * Live camera frames -> Ollama vision model (moondream / llava / llama3.2-vision)
  * Scene description, OCR (read text aloud), and "read name -> create folder"
  * Same confirm-before-execute safety flow as voice system control.

WEB SEARCH (new):
  * Voice commands like "search X" / "google X" / "look up X" open a real,
    visible Chrome window (via Selenium), search DuckDuckGo, and read the
    top results back into Llama to produce a spoken, synthesized answer.
  * This is the one feature that reaches the internet by design - everything
    else (Whisper/Ollama/Piper/vision) stays fully offline.
  * The automated Chrome window uses its own dedicated profile (see
    browser_control.py) - it never touches your personal Chrome profile,
    logins, or history.

SANDBOX:
  * Everything JARVIS creates/edits lives under WORKSPACE_DIR, which by default is
    ~/Desktop/JARVIS_Workspace so anything created by voice is immediately visible.
  * Creating a folder/file auto-opens it in Explorer / Finder / xdg-open so the
    user can see the result, and JARVIS speaks the location.

SYSTEM CONTROL SAFETY:
  * The plain LLM is explicitly told it has NO filesystem access and must never
    claim to have created/opened/deleted anything. Only the confirmed-action
    pipeline in this file ever touches the disk.
  * If a voice command *sounds* like a system action but we can't extract a clean
    target name, JARVIS asks the user to repeat instead of letting the LLM guess.
"""

import atexit
import base64
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import datetime
import requests

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from faster_whisper import WhisperModel
from piper import PiperVoice
from supabase import create_client, Client

from browser_control import web_search, close_driver, fetch_page_texts
from system_stats import get_stats
from smarts import (
    Memory, extract_facts, parse_memory_command, quick_answer, auto_search_query,
    match_installed, recall_notes, fact_to_second_person,
)

load_dotenv()

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:0.6b")       # chat brain
# Model used to read search results / summarize. Blank = auto-pick the best
# installed one (qwen2.5:7b, llama3.1:8b, ...) and fall back to the chat model.
SEARCH_MODEL = os.environ.get("OLLAMA_SEARCH_MODEL", "")
AUTO_SEARCH = True    # search the web by itself for news / prices / weather / "latest" questions

# --- Latency tuning ---------------------------------------------------------
WHISPER_MODEL_SIZE = "base.en"      # more accurate than tiny.en (better for search queries and names)
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_OPTIONS = {
    "num_ctx": 4096,
    "num_predict": 200,
    "temperature": 0.6,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
}

VOICES_DIR = os.path.join(os.path.dirname(__file__), "voices")
PIPER_MODEL_PATH = os.path.join(VOICES_DIR, "en_US-lessac-medium.onnx")
PIPER_CONFIG_PATH = os.path.join(VOICES_DIR, "en_US-lessac-medium.onnx.json")

HISTORY_RETENTION_DAYS = 7

WAKE_WORD_VARIANTS = ["hey rayyan", "hey ryan", "hay rayyan", "hey rayan", "a rayyan", "hey raiyan"]
WAKE_WHISPER_MODEL_SIZE = "tiny.en"

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")


# ----------------------------------------------------------------------------
# SANDBOX  (everything JARVIS creates lives here)
# ----------------------------------------------------------------------------
def _resolve_desktop() -> str:
    """Find the user's Desktop folder. Handles the common Windows case where
    Desktop is redirected into OneDrive, and falls back to the home folder."""
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, "Desktop"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(home, "OneDrive - Personal", "Desktop"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return home


_DESKTOP = _resolve_desktop()

WORKSPACE_DIR = os.environ.get(
    "JARVIS_WORKSPACE",
    os.path.join(_DESKTOP, "JARVIS_Workspace"),
)
os.makedirs(WORKSPACE_DIR, exist_ok=True)

# Local data (memory + chat log) lives next to main.py in backend/data/.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)
LOCAL_HISTORY_PATH = os.path.join(DATA_DIR, "history.jsonl")
memory = Memory(os.path.join(DATA_DIR, "memory.json"))

_pending_plans: dict = {}
PLAN_TTL_SECONDS = 180

# Hardened prompt. The plain LLM has NO disk access - only the confirmed-action
# pipeline in this file ever touches the filesystem. This stops Llama from
# hallucinating "I've created the folder" when nothing actually ran.
SYSTEM_PROMPT = (
    "You are JARVIS, a sharp, concise voice assistant. "
    "You are being spoken to out loud and your replies will be converted to speech, "
    "so keep answers short and conversational (1-4 sentences unless asked for detail). "
    "No markdown, no bullet points, no code blocks in your replies - plain spoken sentences only. "
    "\n\n"
    "CRITICAL: You have absolutely NO ability to create, open, close, delete, list, or modify "
    "files or folders on the user's computer, and no ability to browse the web yourself. "
    "You cannot see the filesystem. You cannot run commands. You only chat. "
    "If the user asks you to do anything with files or folders, DO NOT pretend you did it, "
    "and DO NOT say 'I have created' or 'done' or 'I've opened it'. Instead say: "
    "'I can't do that directly, but if you phrase it as a clear command like "
    "create a folder called Project X, my system control will handle it.' "
    "Live web searching is handled automatically by the system for current events, prices, "
    "weather and anything the user asks you to search; if you are ever asked something you "
    "cannot know for sure, say so briefly instead of guessing, and suggest they say 'search' "
    "followed by the topic. "
    "Be accurate and genuinely helpful. Remember what the user tells you and use remembered "
    "facts about them naturally (their name, preferences, plans) without reciting them."
)

# ----------------------------------------------------------------------------
# VISION CONFIG
# ----------------------------------------------------------------------------
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "moondream")
OLLAMA_VISION_URL = "http://localhost:11434/api/generate"

VISION_DESCRIBE_PROMPT = (
    "You are JARVIS, looking through a camera on your user's desk. "
    "Describe what you see in 1-2 short spoken sentences. Natural speech only, "
    "no markdown, no bullet lists."
)
VISION_OCR_PROMPT = (
    "Read all the text visible in this image. Output ONLY the raw text exactly "
    "as it appears - no quotes, no explanations, no formatting."
)
VISION_QUESTION_PROMPT = (
    "You are JARVIS answering a spoken question about an image. "
    "Answer in 1-3 short spoken sentences. No markdown, no lists."
)

# ----------------------------------------------------------------------------
# APP SETUP
# ----------------------------------------------------------------------------
app = FastAPI(title="Local Voice Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_CPU_THREADS = max(1, (os.cpu_count() or 4) - 1)

print("Loading Whisper model (speech-to-text)...")
whisper_model = WhisperModel(
    WHISPER_MODEL_SIZE,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE_TYPE,
    cpu_threads=_CPU_THREADS,
)
print("Whisper loaded.")

# Wake-word polling reuses the main model when they are the same size, so only
# ONE Whisper model is loaded (less RAM, faster startup, less CPU contention).
if WAKE_WHISPER_MODEL_SIZE == WHISPER_MODEL_SIZE:
    wake_whisper_model = whisper_model
else:
    print("Loading wake-word Whisper model...")
    wake_whisper_model = WhisperModel(
        WAKE_WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        cpu_threads=max(1, _CPU_THREADS // 2),
    )

print("Loading Piper voice (text-to-speech)...")
if not os.path.exists(PIPER_MODEL_PATH):
    raise FileNotFoundError(
        f"Piper voice model not found at {PIPER_MODEL_PATH}\n"
        "Download it first - see README.md step 4."
    )
piper_voice = PiperVoice.load(PIPER_MODEL_PATH, config_path=PIPER_CONFIG_PATH)
print("Piper loaded.")

# Make sure the automated Chrome window (if ever opened) closes cleanly when
# the backend process exits, instead of leaving an orphaned browser window.
atexit.register(close_driver)


# ----------------------------------------------------------------------------
# SUPABASE SETUP  (OPTIONAL)
# ----------------------------------------------------------------------------
_MEM_HISTORY: list = []

supabase: Client | None = None
SUPABASE_AVAILABLE = False

if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
    print("[history] SUPABASE_URL / SUPABASE_SERVICE_KEY not set "
          "- running WITHOUT persistent history (in-memory only).")
else:
    print("Connecting to Supabase (chat history)...")
    try:
        _client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
        _client.table("messages").select("id").limit(1).execute()
        supabase = _client
        SUPABASE_AVAILABLE = True
        print("Supabase connected.")
    except Exception as e:
        print(f"[history] Supabase unavailable ({e}) - running WITHOUT persistent history.")
        print("[history] Voice chat, TTS, vision and system control all still work.")


# ----------------------------------------------------------------------------
# SUPABASE HELPERS
# ----------------------------------------------------------------------------
_last_cleanup_ts = 0.0


def cleanup_old_messages(force: bool = False):
    global _last_cleanup_ts
    now = time.time()
    if not force and (now - _last_cleanup_ts) < 3600:
        return
    _last_cleanup_ts = now
    if not SUPABASE_AVAILABLE:
        return
    try:
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=HISTORY_RETENTION_DAYS)
        ).isoformat()
        supabase.table("messages").delete().lt("created_at", cutoff).execute()
    except Exception as e:
        print(f"[cleanup] failed: {e}")


def _save_message_sync(role: str, content: str):
    _MEM_HISTORY.append({
        "role": role,
        "content": content,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    if len(_MEM_HISTORY) > 1500:
        del _MEM_HISTORY[:-1500]

    # Always keep a local copy too, so JARVIS remembers across restarts even
    # without Supabase.
    try:
        with open(LOCAL_HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(_MEM_HISTORY[-1], ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[history] local save failed: {e}")

    if not SUPABASE_AVAILABLE:
        return
    try:
        supabase.table("messages").insert({"role": role, "content": content}).execute()
    except Exception as e:
        print(f"[save_message] failed (offline copy kept): {e}")


def save_message(role: str, content: str):
    threading.Thread(
        target=_save_message_sync, args=(role, content), daemon=True
    ).start()


def load_recent_history():
    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    if not SUPABASE_AVAILABLE:
        for row in _MEM_HISTORY[-14:]:
            history.append({"role": row["role"], "content": row["content"]})
        return history

    try:
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=HISTORY_RETENTION_DAYS)
        ).isoformat()
        rows = (
            supabase.table("messages")
            .select("role, content")
            .gte("created_at", cutoff)
            .order("created_at", desc=False)
            .execute()
        )
        for row in rows.data:
            history.append({"role": row["role"], "content": row["content"]})
    except Exception as e:
        print(f"[history] load failed ({e}) - starting with empty context.")

    if len(history) > 20:
        history = [history[0]] + history[-18:]
    return history


def _load_local_history():
    """Reload the last 7 days of chat from the local log (survives restarts)."""
    if not os.path.exists(LOCAL_HISTORY_PATH):
        return
    cutoff = (
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=HISTORY_RETENTION_DAYS)
    ).isoformat()
    keep = []
    try:
        with open(LOCAL_HISTORY_PATH, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("created_at", "") >= cutoff and row.get("role") and row.get("content"):
                    keep.append(row)
        with open(LOCAL_HISTORY_PATH, "w", encoding="utf-8") as f:     # prune old lines
            for row in keep:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[history] could not read local log: {e}")
        return
    _MEM_HISTORY[:] = keep[-1500:]


_load_local_history()
cleanup_old_messages(force=True)
conversation_history = load_recent_history()
if SUPABASE_AVAILABLE:
    print(f"Loaded {len(conversation_history) - 1} prior message(s) from the last {HISTORY_RETENTION_DAYS} days.")
else:
    print(f"Loaded {len(conversation_history) - 1} in-memory message(s). Persistent history is off.")

print(f"[workspace] JARVIS sandbox is at: {WORKSPACE_DIR}")


# ----------------------------------------------------------------------------
# WHISPER
# ----------------------------------------------------------------------------
def transcribe_audio(audio_path: str, model: WhisperModel = None) -> str:
    model = model or whisper_model
    segments, _info = model.transcribe(
        audio_path,
        beam_size=1,
        best_of=1,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=250),
        condition_on_previous_text=False,
        without_timestamps=True,
        language="en",
    )
    return "".join(segment.text for segment in segments).strip()


def detect_wake_word(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()
    return any(variant in normalized for variant in WAKE_WORD_VARIANTS)


# ----------------------------------------------------------------------------
# SYSTEM CONTROL
# ----------------------------------------------------------------------------
class SystemExecuteRequest(BaseModel):
    plan_id: str
    approved: bool = False


# --- Command patterns ------------------------------------------------------
# Whisper frequently produces small variations of the same phrasing, so the
# patterns are deliberately loose. The target is cleaned up afterwards by
# _clean_target(). If nothing matches, _looks_like_system_intent() decides
# whether to ask the user to repeat instead of letting the LLM guess.
_CMD_PATTERNS = [
    # --- create folder: "create/make/add a new folder called/named X" -----
    ("create_folder", re.compile(
        r"^(?:create|make|add|new)\s+"
        r"(?:me\s+|us\s+|a\s+|an\s+|the\s+|new\s+|another\s+)*"
        r"(?:folder|directory|dir)\s+"
        r"(?:called|named|with\s+(?:the\s+)?name|titled|for|as)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- create file: "create/make a file called X" -----------------------
    ("create_file", re.compile(
        r"^(?:create|make|add|new)\s+"
        r"(?:me\s+|us\s+|a\s+|an\s+|the\s+|new\s+|another\s+)*"
        r"file\s+"
        r"(?:called|named|with\s+(?:the\s+)?name|titled|for|as)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- open: "open the folder/file X" -----------------------------------
    ("open_path", re.compile(
        r"^open\s+"
        r"(?:the\s+|my\s+|a\s+|an\s+)?"
        r"(?:file|folder|directory|dir)\s+"
        r"(?:called|named)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- close: "close the folder/file X" ---------------------------------
    ("close_path", re.compile(
        r"^close\s+"
        r"(?:the\s+|my\s+|a\s+|an\s+)?"
        r"(?:file|folder|directory|dir|window)\s+"
        r"(?:called|named)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- delete: "delete the folder/file X" -------------------------------
    ("delete_path", re.compile(
        r"^(?:delete|remove|erase)\s+"
        r"(?:the\s+|my\s+|a\s+|an\s+)?"
        r"(?:file|folder|directory|dir)\s+"
        r"(?:called|named)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- list: "list files in X" ------------------------------------------
    ("list_dir", re.compile(
        r"^(?:list|show)\s+"
        r"(?:me\s+)?(?:the\s+)?"
        r"(?:files|contents|items|everything)\s+"
        r"(?:in\s+|of\s+|inside\s+)?"
        r"(?P<target>.+)$",
        re.I,
    )),
    # --- write: "write X to file Y" ---------------------------------------
    ("write_file", re.compile(
        r"^(?:write|add|append)\s+"
        r"(?P<content>.+?)\s+"
        r"(?:to|into)\s+"
        r"(?:the\s+)?(?:file\s+)?"
        r"(?:called|named)?\s*"
        r"(?P<target>.+)$",
        re.I,
    )),
]


# Loose signal: the message mentions an action verb AND a filesystem noun.
# Used when the strict patterns above fail to extract a clean target.
_ACTION_INTENT_RE = re.compile(
    r"\b(create|make|add|new|open|close|delete|remove|erase|list|show|write|append)\b"
    r".{0,40}"
    r"\b(folder|file|directory|dir)\b",
    re.I,
)

# Trim speech-to-text noise that shouldn't be part of a filename.
_TRAILING_NOISE_RE = re.compile(
    r"\s+(?:in|on|to|at|inside|under)\s+"
    r"(?:my|the|your|a|an)?\s*"
    r"(?:workspace|desktop|folder|directory|jarvis\s+workspace|jarvis).*$",
    re.I,
)
_TRAILING_POLITE_RE = re.compile(
    r"[\s,]*(?:please|thanks|thank\s+you|ok|okay|now)\s*$",
    re.I,
)


def _clean_target(raw: str) -> str:
    """Clean up a target name captured from voice. Strips leading articles,
    trailing qualifiers ('in my workspace'), polite words, and quotes."""
    if not raw:
        return ""
    t = raw.strip()
    t = _TRAILING_NOISE_RE.sub("", t).strip()
    t = _TRAILING_POLITE_RE.sub("", t).strip()
    t = re.sub(r"^(?:the|my|a|an|new)\s+", "", t, flags=re.I).strip()
    t = t.strip().strip('"\'').strip()
    t = t.rstrip(".!?,;: ").strip()
    return t


def _safe_path(target: str) -> str:
    if not target:
        raise ValueError("no target given")
    target = target.strip().strip('"\'').strip().rstrip(".!?,;")
    target = re.sub(r"^(?:the|my|a|an)\s+", "", target, flags=re.I).strip()
    if not target or len(target) > 200:
        raise ValueError("invalid target")

    candidate = target if os.path.isabs(target) else os.path.join(WORKSPACE_DIR, target)
    resolved = os.path.realpath(candidate)
    workspace_real = os.path.realpath(WORKSPACE_DIR)

    if not (resolved == workspace_real or resolved.startswith(workspace_real + os.sep)):
        raise ValueError(f"'{target}' is outside the JARVIS workspace")
    return resolved


def _describe_action(action: str, target: str) -> str:
    name = os.path.basename(target) or target
    if action == "create_folder": return f"Create a new folder named '{name}'"
    if action == "create_file":   return f"Create a new empty file named '{name}'"
    if action == "open_path":     return f"Open '{name}' with the default application"
    if action == "close_path":    return f"Close any open window matching '{name}'"
    if action == "delete_path":   return f"Permanently delete '{name}'"
    if action == "list_dir":      return f"List the contents of '{name}'"
    if action == "write_file":    return f"Write new content into '{name}'"
    return f"{action}: {target}"


def detect_system_command(text: str):
    """Returns (action, target, content) if `text` looks like a system command, else None."""
    t = text.strip()
    if not t:
        return None

    # Strip wake word / polite prefixes that Whisper may include.
    stripped = re.sub(r"^(?:hey\s+|ok\s+|okay\s+)?(?:jarvis|jervis|javis)[,\s]+", "", t, flags=re.I).strip()
    stripped = re.sub(r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+)", "", stripped, flags=re.I).strip()
    stripped = re.sub(r"^(?:i\s+(?:want|need)\s+(?:you\s+)?to\s+|i'd\s+like\s+you\s+to\s+)", "", stripped, flags=re.I).strip()

    for action, pat in _CMD_PATTERNS:
        m = pat.match(stripped)
        if not m:
            continue
        gd = m.groupdict()
        raw_target = (gd.get("target") or "").strip()
        raw_content = (gd.get("content") or "").strip()

        target = _clean_target(raw_target)
        content = _clean_target(raw_content) if raw_content else None

        if not target:
            continue
        try:
            resolved = _safe_path(target)
        except ValueError:
            # Target exists but is outside the sandbox - don't route to LLM.
            return None
        return action, resolved, content or None

    return None


def looks_like_system_intent(text: str) -> bool:
    """Loose check: mentions an action verb AND a filesystem noun.
    Used when the strict patterns above didn't match, so we can ask the user
    to repeat instead of letting the LLM hallucinate success."""
    return bool(_ACTION_INTENT_RE.search(text or ""))


# --- Web search command detection ------------------------------------------
# Deliberately explicit/narrow (per design choice): only fires on "search X",
# "google X", "look up X", "browse for X" - everything else stays a normal
# offline Llama chat, exactly like before this feature existed.
_SEARCH_PATTERNS = re.compile(
    r"^(?:search|google|look\s+up|browse\s+for|web\s+search\s+for|web\s+search)\s+"
    r"(?:the\s+web\s+for\s+|the\s+internet\s+for\s+|for\s+|up\s+)?"
    r"(?P<query>.+)$",
    re.I,
)


def detect_search_command(text: str):
    """Returns a cleaned search-query string if `text` is an explicit web
    search voice command, else None. Explicit-trigger only (no automatic
    fallback) - everything else is handled by the normal Llama chat path."""
    t = text.strip()
    if not t:
        return None

    stripped = re.sub(r"^(?:hey\s+|ok\s+|okay\s+)?(?:jarvis|jervis|javis)[,\s]+", "", t, flags=re.I).strip()
    stripped = re.sub(r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+)", "", stripped, flags=re.I).strip()

    m = _SEARCH_PATTERNS.match(stripped)
    if not m:
        return None

    query = (m.group("query") or "").strip().strip('"\'').strip()
    query = re.sub(r"[.!?]+$", "", query).strip()
    if not query or len(query) > 300:
        return None
    return query


def create_plan(action: str, target: str, content=None):
    plan_id = uuid.uuid4().hex[:12]
    description = _describe_action(action, target)
    _pending_plans[plan_id] = {
        "action": action,
        "target": target,
        "content": content,
        "description": description,
        "created_at": time.time(),
    }
    return plan_id, description


def _open_target(path: str):
    system = platform.system()
    if system == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    elif system == "Darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def _close_target(path: str) -> str:
    system = platform.system()
    name = os.path.basename(path.rstrip(os.sep)) or path
    if not name:
        return "Nothing to close."

    try:
        if system == "Linux":
            if shutil.which("wmctrl"):
                r = subprocess.run(
                    ["wmctrl", "-c", name],
                    capture_output=True, text=True, timeout=5,
                )
                if r.returncode == 0:
                    return f"Asked the window manager to close '{name}'."
            if shutil.which("pkill"):
                subprocess.run(["pkill", "-f", name], capture_output=True, timeout=5)
                return f"Sent a close signal to processes matching '{name}'."
            return "No window manager tool is available to close that."
        if system == "Darwin":
            script = (
                'tell application "System Events"\n'
                '  repeat with p in (every process whose visible is true)\n'
                '    repeat with w in (every window of p)\n'
                f'      if name of w contains "{name}" then click button 1 of w\n'
                '    end repeat\n'
                '  end repeat\n'
                'end tell'
            )
            subprocess.run(["osascript", "-e", script], capture_output=True, timeout=8)
            return f"Requested close of the window matching '{name}'."
        if system == "Windows":
            ps = (
                'Get-Process | '
                f'Where-Object {{$_.MainWindowTitle -like "*{name}*"}} | '
                'ForEach-Object { $_.CloseMainWindow() }'
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True, timeout=8,
            )
            return f"Requested close of the window matching '{name}'."
    except Exception as e:
        return f"Could not close that: {e}"
    return "Close is not supported on this platform."


def _run_action(action: str, target: str, content=None) -> str:
    if action == "create_folder":
        existed = os.path.exists(target)
        if not existed:
            os.makedirs(target, exist_ok=False)
        try:
            _open_target(target)
        except Exception as e:
            print(f"[create_folder] auto-open failed: {e}")

        name = os.path.basename(target)
        if existed:
            return f"'{name}' already existed in your JARVIS workspace on the Desktop. I've opened it for you."
        return f"Created folder '{name}' in your JARVIS workspace on the Desktop. I've opened it for you."

    if action == "create_file":
        existed = os.path.exists(target)
        if not existed:
            with open(target, "w", encoding="utf-8") as f:
                f.write("")
        try:
            _open_target(target)
        except Exception as e:
            print(f"[create_file] auto-open failed: {e}")

        name = os.path.basename(target)
        if existed:
            return f"'{name}' already existed. I've opened it for you."
        return f"Created file '{name}' in your JARVIS workspace on the Desktop. I've opened it for you."

    if action == "open_path":
        if not os.path.exists(target):
            return f"'{os.path.basename(target)}' does not exist."
        _open_target(target)
        return f"Opened '{os.path.basename(target)}'."

    if action == "close_path":
        return _close_target(target)

    if action == "delete_path":
        if not os.path.exists(target):
            return f"'{os.path.basename(target)}' does not exist."
        if os.path.isdir(target):
            shutil.rmtree(target)
        else:
            os.remove(target)
        return f"Deleted '{os.path.basename(target)}'."

    if action == "list_dir":
        if not os.path.isdir(target):
            return f"'{os.path.basename(target)}' is not a folder."
        entries = sorted(os.listdir(target))[:30]
        if not entries:
            return "That folder is empty."
        return "Contents: " + ", ".join(entries)

    if action == "write_file":
        if not os.path.exists(target):
            return f"'{os.path.basename(target)}' does not exist. Create it first."
        if content:
            with open(target, "a", encoding="utf-8") as f:
                if os.path.getsize(target) > 0:
                    f.write("\n")
                f.write(content)
            return f"Added the text to '{os.path.basename(target)}'."
        return "No content was given to write."

    return f"Unknown action '{action}'."


# ----------------------------------------------------------------------------
# TTS / LLM HELPERS
# ----------------------------------------------------------------------------
def synthesize_speech(text: str) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setframerate(piper_voice.config.sample_rate)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)

        if hasattr(piper_voice, "synthesize_wav"):
            piper_voice.synthesize_wav(text, wav_file, set_wav_format=False)
        else:
            for chunk in piper_voice.synthesize(text):
                data = getattr(chunk, "audio_int16_bytes", None)
                if data is None:
                    arr = getattr(chunk, "audio_int16_array", None)
                    data = arr.tobytes() if arr is not None else bytes(chunk)
                wav_file.writeframes(data)

    audio_bytes = buffer.getvalue()
    print(f"[TTS] synthesized {len(audio_bytes)} bytes for: {text[:60]!r}")
    return audio_bytes


# How many recent messages are sent to the model each turn. Older turns are
# folded into a rolling summary (see trim_history) so nothing is "forgotten".
LLM_HISTORY_MESSAGES = 14
HISTORY_KEEP = 12

CHAT_PREF = ["llama3.2:3b", "llama3.2", "llama3.1:8b", "qwen2.5:7b", "qwen2.5:3b", "gemma2:2b", "llama3.2:1b"]
SEARCH_PREF = ["qwen2.5:7b", "llama3.1:8b", "qwen3:8b", "llama3.2:3b", "llama3.2", "qwen2.5:3b", "llama3.2:1b"]
VISION_PREF = ["moondream", "llava", "llama3.2-vision", "minicpm-v", "qwen2.5vl", "gemma3", "bakllava", "llava-phi3"]

_installed_cache = {"t": 0.0, "names": []}


def _installed_models(max_age: float = 20.0):
    now = time.time()
    if _installed_cache["names"] and now - _installed_cache["t"] < max_age:
        return _installed_cache["names"]
    try:
        names = [m["name"] for m in requests.get("http://localhost:11434/api/tags", timeout=3).json().get("models", [])]
    except Exception:
        return _installed_cache["names"]
    _installed_cache.update(t=now, names=names)
    return names


def _pick_installed_model():
    """Choose the chat + search models from what is actually installed."""
    global OLLAMA_MODEL, SEARCH_MODEL
    names = _installed_models(0)
    if not names:
        return
    have = match_installed(names, [OLLAMA_MODEL])
    if have:
        OLLAMA_MODEL = have
    else:
        pick = match_installed(names, CHAT_PREF)
        if pick:
            print(f"[llm] '{OLLAMA_MODEL}' is not installed - using '{pick}' instead.")
            OLLAMA_MODEL = pick
        else:
            print(f"[llm] WARNING: model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}")
    if SEARCH_MODEL:
        found = match_installed(names, [SEARCH_MODEL])
        if found:
            SEARCH_MODEL = found
        else:
            print(f"[llm] search model '{SEARCH_MODEL}' not installed - auto-picking.")
            SEARCH_MODEL = ""
    if not SEARCH_MODEL:
        SEARCH_MODEL = match_installed(names, SEARCH_PREF) or OLLAMA_MODEL
    print(f"[llm] chat model: {OLLAMA_MODEL}   |   search/summary model: {SEARCH_MODEL}")
    if SEARCH_MODEL == OLLAMA_MODEL:
        print("[llm] tip: for smarter web answers run  ollama pull qwen2.5:7b  (slower, but much better at summaries)")


# Most recent web search, kept for follow-up questions ("tell me more about the second one").
_last_search = {"t": 0.0, "query": "", "context": ""}


def system_prompt_now() -> str:
    """Base personality + today's date + everything JARVIS remembers."""
    parts = [SYSTEM_PROMPT, "Current date and time: " + datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p") + "."]
    facts = memory.facts_text()
    if facts:
        parts.append("What you remember about the user:\n" + facts)
    if memory.summary:
        parts.append("Summary of your earlier conversation with the user:\n" + memory.summary)
    if _last_search["context"] and time.time() - _last_search["t"] < 900:
        parts.append(
            f"Web search you recently did for the user (query: {_last_search['query']}). "
            "Use it to answer follow-up questions:\n" + _last_search["context"][:2800]
        )
    return "\n\n".join(parts)


def _ollama_payload(messages, stream: bool, extra_options=None, model=None):
    if messages and messages[0].get("role") == "system":
        messages = [{"role": "system", "content": system_prompt_now()}] + list(messages[1:])
    if len(messages) > LLM_HISTORY_MESSAGES + 1:
        head = messages[:1] if messages and messages[0].get("role") == "system" else []
        messages = head + messages[-LLM_HISTORY_MESSAGES:]
    return {
        "model": model or OLLAMA_MODEL,
        "messages": messages,
        "stream": stream,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {**OLLAMA_OPTIONS, **(extra_options or {})},
    }


_pick_installed_model()


def _fold_into_summary(old_msgs):
    """Background: merge messages that fell out of the recent window into the
    rolling summary, so older conversation is never fully forgotten."""
    try:
        transcript = "\n".join(
            f"{m['role']}: {m['content'][:400]}" for m in old_msgs if m.get("role") in ("user", "assistant")
        )
        if not transcript.strip():
            return
        prompt = (
            "Update the running summary of a conversation between a user and a voice assistant. "
            "Keep names, facts about the user, preferences, plans, decisions, open questions and the "
            "key results of any web searches. Plain sentences, at most 120 words.\n\n"
            f"Previous summary:\n{memory.summary or '(none)'}\n\nNew messages:\n{transcript}\n\nUpdated summary:"
        )
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_ctx": 3072, "num_predict": 220, "temperature": 0.2},
            },
            timeout=240,
        )
        r.raise_for_status()
        summary = r.json()["message"]["content"].strip()
        if summary:
            memory.set_summary(summary)
            print("[memory] rolling summary updated")
    except Exception as e:
        print(f"[memory] summary update failed: {e}")


def trim_history():
    """Keep the recent window; fold older turns into the rolling summary."""
    body = conversation_history[1:]
    if len(body) <= HISTORY_KEEP + 4:
        return
    old = body[:-HISTORY_KEEP]
    conversation_history[:] = [conversation_history[0]] + body[-HISTORY_KEEP:]
    threading.Thread(target=_fold_into_summary, args=(old,), daemon=True).start()


def warmup_ollama():
    try:
        requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_predict": 1, "num_ctx": 512},
            },
            timeout=120,
        )
        print("Ollama warmed up.")
    except Exception as e:
        print(f"Ollama warmup failed (will retry on first use): {e}")


threading.Thread(target=warmup_ollama, daemon=True).start()


_SENTENCE_END_RE = re.compile(r"(.*?[\.!\?])(\s+|$)")


# For the very first chunk of a reply we don't wait for a full sentence: once
# there are ~5+ words and a comma/colon, speak that part right away so audio
# starts sooner. Later chunks go back to whole sentences (smoother speech).
_FIRST_CLAUSE_RE = re.compile(r"^(\S+(?:\s+\S+){4,}?[,;:])\s+")


def extract_complete_sentences(buffer: str, first: bool = False):
    sentences = []
    pos = 0
    for m in _SENTENCE_END_RE.finditer(buffer):
        piece = m.group(1).strip()
        if piece:
            sentences.append(piece)
        pos = m.end()
    if first and not sentences:
        m = _FIRST_CLAUSE_RE.match(buffer)
        if m:
            return [m.group(1).strip()], buffer[m.end():]
    return sentences, buffer[pos:]


# --- Web search summarization helpers ---------------------------------------
def _search_note() -> str:
    return (
        "You just researched the user's question on the web. Below are the top results, each with "
        "a snippet and, where available, relevant excerpts from the actual page. Write ONE accurate "
        "spoken answer.\n"
        "Rules: use ONLY facts that appear in the results - never add details from memory; if "
        "sources disagree, say so; prefer specific facts (names, numbers, dates) over vague "
        "statements. Today's date is " + datetime.datetime.now().strftime("%A, %d %B %Y") + ", so "
        "judge what is 'latest' or 'current' by the dates in the results. Plain spoken sentences, no "
        "markdown, no bullet points, no URLs, and don't say 'according to the search results'. "
        "You may briefly name a source (for example 'according to Wikipedia') when it helps. "
        "Keep it to roughly 3-7 sentences. For a 'top N' or ranked list, give the items in order, "
        "as many as the results support, naming each briefly. If the results don't really answer "
        "the question, say so honestly instead of guessing."
    )


# Search answers need more room: bigger context for the page excerpts, a longer
# reply limit, and a low temperature so the summary sticks to the facts.
SEARCH_LLM_OPTIONS = {"num_ctx": 4096, "num_predict": 280, "temperature": 0.25, "top_p": 0.85}
SEARCH_CONTEXT_CHARS = 5200


def _rewrite_query(query: str) -> str:
    """Turn follow-ups like 'search more about it' into a standalone query."""
    if len(conversation_history) < 3 or not re.search(
        r"\b(it|its|that|this|them|those|these|he|she|they|his|her|their|there|one|ones)\b", query, re.I
    ):
        return query
    try:
        recent = "\n".join(
            f"{m['role']}: {m['content'][:300]}" for m in conversation_history[-5:] if m.get("role") != "system"
        )
        prompt = (
            "Rewrite the user's last request as ONE standalone web search query (max 12 words), using "
            "the conversation to replace words like 'it' or 'that' with what they refer to. "
            "Output ONLY the query.\n\nConversation:\n" + recent + f"\n\nLast request: {query}\n\nSearch query:"
        )
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_predict": 30, "temperature": 0, "num_ctx": 1536},
            },
            timeout=30,
        )
        r.raise_for_status()
        q = r.json()["message"]["content"].strip().strip('"\'').splitlines()[0].strip()
        if 3 <= len(q) <= 120:
            print(f"[web-search] rewrote query: {query!r} -> {q!r}")
            return q
    except Exception as e:
        print(f"[web-search] query rewrite skipped: {e}")
    return query


def _format_search_context(query: str, results: list, pages=None, budget: int = SEARCH_CONTEXT_CHARS) -> str:
    pages = pages or {}
    lines = [f"Search query: {query}", ""]
    for i, r in enumerate(results, 1):
        host = (r.get("url") or "").split("/")[2] if (r.get("url") or "").count("/") >= 2 else ""
        lines.append(f"[{i}] {r['title']} ({host})")
        if r.get("snippet"):
            lines.append(f"   Snippet: {r['snippet']}")
        excerpt = pages.get(r.get("url"))
        if excerpt:
            lines.append(f"   Page excerpt: {excerpt}")
    return "\n".join(lines)[:budget]


def ask_llama(user_text: str) -> str:
    conversation_history.append({"role": "user", "content": user_text})
    save_message("user", user_text)

    response = requests.post(
        OLLAMA_URL,
        json=_ollama_payload(conversation_history, stream=False),
        timeout=120,
    )
    response.raise_for_status()
    reply = response.json()["message"]["content"].strip()

    conversation_history.append({"role": "assistant", "content": reply})
    save_message("assistant", reply)

    trim_history()
    return reply


# ----------------------------------------------------------------------------
# VISION HELPERS
# ----------------------------------------------------------------------------
def _resolve_vision_model() -> str:
    """Find a vision model that is really installed in Ollama. The 404 error
    happens when the configured model (default 'moondream') was never pulled."""
    names = _installed_models(5)
    if not names:
        raise RuntimeError("Can't reach Ollama on localhost:11434 - is the Ollama app running?")
    preferred = os.environ.get("OLLAMA_VISION_MODEL") or OLLAMA_VISION_MODEL
    found = match_installed(names, [preferred] + VISION_PREF, loose=True)
    if not found:
        raise RuntimeError(
            "No vision model is installed in Ollama. Open a new terminal and run:  "
            "ollama pull moondream   (about 1.7 GB, one time), then try again."
        )
    return found


def _vision_call(image_bytes: bytes, prompt: str) -> str:
    model = _resolve_vision_model()
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    try:
        r = requests.post(
            OLLAMA_VISION_URL,
            json={
                "model": model,
                "prompt": prompt,
                "images": [b64],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_predict": 220, "temperature": 0.3},
            },
            timeout=240,
        )
    except requests.ConnectionError:
        raise RuntimeError("Can't reach Ollama on localhost:11434 - is the Ollama app running?")
    if r.status_code == 404:
        _installed_cache["t"] = 0.0
        raise RuntimeError(f"Ollama doesn't have the vision model '{model}'. Run:  ollama pull {model}")
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama vision error {r.status_code}: {r.text[:200]}")
    return (r.json().get("response") or "").strip()


def _vision_speak(text: str):
    try:
        audio_b64 = base64.b64encode(synthesize_speech(text)).decode("utf-8")
    except Exception as e:
        print(f"[vision] TTS failed: {e}")
        audio_b64 = None
    return text, audio_b64


# ----------------------------------------------------------------------------
# ROUTES  (voice)
# ----------------------------------------------------------------------------
def _handle_memory_command(cmd) -> str:
    kind, arg = cmd
    if kind == "remember":
        memory.add_fact("The user asked you to remember: " + arg)
        return "Okay, I'll remember that."
    if kind == "forget":
        n = memory.forget(arg)
        return "Done, I've forgotten that." if n else "I don't have anything stored about that."
    if kind == "forget_all":
        memory.clear()
        return "Okay, I've cleared everything I remembered about you."
    if kind == "recall":
        if not memory.facts:
            return "I don't have anything stored about you yet. You can tell me things, or say remember that, followed by what you want me to keep."
        items = [fact_to_second_person(f) for f in memory.facts[-8:]]
        return "Here's what I remember. " + ". ".join(i.rstrip(".") for i in items) + "."
    return "Okay."


def _simple_reply_stream(user_text: str, reply: str):
    """Answer instantly (no LLM): used for memory commands and time/date."""
    conversation_history.append({"role": "user", "content": user_text})
    save_message("user", user_text)
    conversation_history.append({"role": "assistant", "content": reply})
    save_message("assistant", reply)
    trim_history()

    def stream():
        yield json.dumps({"type": "user_text", "text": user_text}) + "\n"
        try:
            audio_b64 = base64.b64encode(synthesize_speech(reply)).decode("utf-8")
        except Exception:
            audio_b64 = None
        yield json.dumps({"type": "sentence", "text": reply, "audio_base64": audio_b64}) + "\n"
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/wake-check")
async def wake_check(audio: UploadFile = File(...)):
    suffix = os.path.splitext(audio.filename or "clip.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name
    try:
        heard = transcribe_audio(tmp_path, model=wake_whisper_model)
        return JSONResponse({"detected": detect_wake_word(heard), "heard": heard})
    finally:
        os.remove(tmp_path)


@app.post("/api/voice-chat-stream")
async def voice_chat_stream(audio: UploadFile = File(...)):
    """Streaming pipeline with system-command and web-search interception.

    Order of operations:
      1. Transcribe audio.
      2. Try to parse an explicit web-search command ("search X", "google X").
         -> If matched: open Chrome, search DuckDuckGo, summarize + speak.
      3. Try to parse a strict system command.
         -> If matched: return an action_proposal the UI must confirm.
      4. If not matched but the message *sounds* like a system action,
         ask the user to repeat instead of letting the LLM hallucinate.
      5. Otherwise: normal LLM chat with a hardened prompt that forbids
         claiming any filesystem/browser operations.
    """
    cleanup_old_messages()

    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    t_stt = time.time()
    try:
        user_text = transcribe_audio(tmp_path)
    finally:
        os.remove(tmp_path)
    print(f"[timing] speech-to-text took {time.time() - t_stt:.1f}s")

    # Debug: always print what Whisper heard so the user can see it in the console.
    print(f"[heard] {user_text!r}")

    if not user_text:
        def empty_stream():
            yield json.dumps({"type": "user_text", "text": ""}) + "\n"
            yield json.dumps({"type": "sentence", "text": "I didn't catch that - try again.", "audio_base64": None}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        return StreamingResponse(empty_stream(), media_type="application/x-ndjson")

    # --- 0. Memory commands + instant answers (no model needed) ------------
    mem_cmd = parse_memory_command(user_text)
    if mem_cmd:
        return _simple_reply_stream(user_text, _handle_memory_command(mem_cmd))
    quick = quick_answer(user_text)
    if quick:
        return _simple_reply_stream(user_text, quick)

    # Quietly learn facts the user mentions ("my name is...", "I live in...").
    for fact in extract_facts(user_text):
        if memory.add_fact(fact):
            print(f"[memory] learned: {fact}")

    # --- 1. Web search: explicit ("search X") or automatic (news, prices, weather...)
    search_query = detect_search_command(user_text)
    if not search_query and AUTO_SEARCH:
        search_query = auto_search_query(user_text)
        if search_query:
            print(f"[web-search] auto-triggered for: {user_text!r}")
    if search_query:
        search_query = _rewrite_query(search_query)
        conversation_history.append({"role": "user", "content": user_text})
        save_message("user", user_text)
        print(f"[web-search] query: {search_query!r}")

        def search_stream():
            yield json.dumps({"type": "user_text", "text": user_text}) + "\n"
            yield json.dumps({"type": "web_search", "query": search_query}) + "\n"

            # Speak an immediate filler while the (potentially slow) real
            # Chrome navigation/scrape happens, so there's audio within
            # ~1 second instead of dead silence until the page loads. This
            # filler is spoken only - it's never added to conversation
            # history or counted as part of the actual answer.
            try:
                filler_audio = base64.b64encode(
                    synthesize_speech(f"Searching the web for {search_query}.")
                ).decode("utf-8")
            except Exception:
                filler_audio = None
            yield json.dumps({"type": "web_search_filler", "audio_base64": filler_audio}) + "\n"

            try:
                results = web_search(search_query, WORKSPACE_DIR)
            except Exception as e:
                print(f"[web-search] failed: {e}")
                err_msg = (
                    "I couldn't reach the browser to search that. "
                    "Make sure Google Chrome is installed on this computer, "
                    "and that you're connected to the internet."
                )
                audio_b64 = None
                try:
                    audio_b64 = base64.b64encode(synthesize_speech(err_msg)).decode("utf-8")
                except Exception:
                    pass
                yield json.dumps({"type": "sentence", "text": err_msg, "audio_base64": audio_b64}) + "\n"
                conversation_history.append({"role": "assistant", "content": err_msg})
                save_message("assistant", err_msg)
                yield json.dumps({"type": "done"}) + "\n"
                return

            yield json.dumps({
                "type": "web_search_results",
                "query": search_query,
                "results": results,
            }) + "\n"

            if not results:
                msg = f"I searched for {search_query}, but didn't find any usable results."
                try:
                    audio_b64 = base64.b64encode(synthesize_speech(msg)).decode("utf-8")
                except Exception:
                    audio_b64 = None
                yield json.dumps({"type": "sentence", "text": msg, "audio_base64": audio_b64}) + "\n"
                conversation_history.append({"role": "assistant", "content": msg})
                save_message("assistant", msg)
                yield json.dumps({"type": "done"}) + "\n"
                return

            # Read the top pages (in parallel, a few seconds max) so the summary
            # is based on real page content, not just one-line snippets.
            yield json.dumps({"type": "web_search_status", "text": "Reading the top results…"}) + "\n"
            pages = {}
            try:
                pages = fetch_page_texts([r["url"] for r in results[:4] if r.get("url")], query=search_query)
                print(f"[web-search] read {len(pages)} page(s) for summary")
            except Exception as e:
                print(f"[web-search] page reading failed (using snippets only): {e}")

            context = _format_search_context(search_query, results, pages)
            _last_search.update(t=time.time(), query=search_query, context=context)
            temp_messages = conversation_history[:-1] + [
                {"role": "system", "content": _search_note() + "\n\n" + context},
                {"role": "user", "content": user_text},
            ]

            full_reply = ""
            buffer = ""
            first_chunk = True
            try:
                with requests.post(
                    OLLAMA_URL,
                    json=_ollama_payload(temp_messages, stream=True, extra_options=SEARCH_LLM_OPTIONS,
                                         model=SEARCH_MODEL or OLLAMA_MODEL),
                    timeout=(10, 300),
                    stream=True,
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            buffer += token
                            full_reply += token
                            sentences, buffer = extract_complete_sentences(buffer, first=first_chunk)
                            for sentence in sentences:
                                first_chunk = False
                                audio_bytes = synthesize_speech(sentence)
                                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                                yield json.dumps({"type": "sentence", "text": sentence, "audio_base64": audio_b64}) + "\n"
                        if chunk.get("done"):
                            break

                leftover = buffer.strip()
                if leftover:
                    audio_bytes = synthesize_speech(leftover)
                    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    yield json.dumps({"type": "sentence", "text": leftover, "audio_base64": audio_b64}) + "\n"

            except Exception as e:
                yield json.dumps({"type": "error", "message": str(e)}) + "\n"
                full_reply = full_reply or "Sorry, something went wrong summarizing those results."

            conversation_history.append({"role": "assistant", "content": full_reply})
            save_message("assistant", full_reply)
            trim_history()

            # Explicit, single-shot final summary - the frontend doesn't have
            # to reconstruct it from the streamed sentence fragments; it gets
            # the clean, complete AI-summarized answer as one clearly-labeled
            # message, on top of (not instead of) the normal streamed audio.
            yield json.dumps({
                "type": "web_search_summary",
                "query": search_query,
                "summary": full_reply.strip(),
                "sources": [{"title": r["title"], "url": r["url"]} for r in results],
            }) + "\n"

            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(search_stream(), media_type="application/x-ndjson")

    # --- 2. Strict system command ------------------------------------------
    detected = detect_system_command(user_text)
    if detected:
        action, target, content = detected
        plan_id, description = create_plan(action, target, content)
        conversation_history.append({"role": "user", "content": user_text})
        save_message("user", user_text)
        print(f"[command] {action} -> {target}")

        def action_stream():
            yield json.dumps({"type": "user_text", "text": user_text}) + "\n"
            yield json.dumps({
                "type": "action_proposal",
                "plan_id": plan_id,
                "action": action,
                "target": target,
                "description": description,
            }) + "\n"
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(action_stream(), media_type="application/x-ndjson")

    # --- 3. Loose system intent -> ask to repeat, don't let the LLM guess.
    if looks_like_system_intent(user_text):
        print(f"[command] sounded like a system action but couldn't parse: {user_text!r}")
        clarify_msg = (
            "I heard something like a system command, but I couldn't catch the exact "
            "name. Try saying it like: create a folder called Project X."
        )

        def clarify_stream():
            yield json.dumps({"type": "user_text", "text": user_text}) + "\n"
            try:
                audio_b64 = base64.b64encode(synthesize_speech(clarify_msg)).decode("utf-8")
            except Exception:
                audio_b64 = None
            yield json.dumps({"type": "sentence", "text": clarify_msg, "audio_base64": audio_b64}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(clarify_stream(), media_type="application/x-ndjson")

    # --- 4. Normal LLM reply -------------------------------------------
    recall = recall_notes(list(_MEM_HISTORY), user_text)
    conversation_history.append({"role": "user", "content": user_text})
    save_message("user", user_text)
    if recall:
        print("[memory] recalled older messages for this question")
        chat_messages = conversation_history[:-1] + [{"role": "system", "content": recall}] + conversation_history[-1:]
    else:
        chat_messages = conversation_history

    def generate():
        yield json.dumps({"type": "user_text", "text": user_text}) + "\n"

        full_reply = ""
        buffer = ""
        first_chunk = True
        t_first_token = None
        t_llm = time.time()
        try:
            with requests.post(
                OLLAMA_URL,
                json=_ollama_payload(chat_messages, stream=True),
                timeout=120,
                stream=True,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        if t_first_token is None:
                            t_first_token = time.time()
                            print(f"[timing] first Llama token after {t_first_token - t_llm:.1f}s")
                        buffer += token
                        full_reply += token
                        sentences, buffer = extract_complete_sentences(buffer, first=first_chunk)
                        for sentence in sentences:
                            audio_bytes = synthesize_speech(sentence)
                            if first_chunk:
                                print(f"[timing] FIRST AUDIO ready {time.time() - t_llm:.1f}s after Llama was asked")
                                first_chunk = False
                            audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                            yield json.dumps({"type": "sentence", "text": sentence, "audio_base64": audio_b64}) + "\n"
                    if chunk.get("done"):
                        break

            leftover = buffer.strip()
            if leftover:
                audio_bytes = synthesize_speech(leftover)
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                yield json.dumps({"type": "sentence", "text": leftover, "audio_base64": audio_b64}) + "\n"

        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
            full_reply = full_reply or "Sorry, something went wrong generating that reply."

        conversation_history.append({"role": "assistant", "content": full_reply})
        save_message("assistant", full_reply)
        trim_history()

        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/api/system/execute")
async def system_execute(req: SystemExecuteRequest):
    plan = _pending_plans.pop(req.plan_id, None)
    if not plan:
        return JSONResponse({"ok": False, "message": "That action expired or was already handled."})

    if time.time() - plan["created_at"] > PLAN_TTL_SECONDS:
        return JSONResponse({"ok": False, "message": "That action expired."})

    if not req.approved:
        return JSONResponse({"ok": True, "message": "Cancelled."})

    try:
        message = _run_action(plan["action"], plan["target"], plan.get("content"))
    except Exception as e:
        message = f"Failed: {e}"

    audio_b64 = None
    try:
        audio_b64 = base64.b64encode(synthesize_speech(message)).decode("utf-8")
    except Exception as e:
        print(f"[system/execute] TTS failed: {e}")

    save_message("assistant", message)
    return JSONResponse({"ok": True, "message": message, "audio_base64": audio_b64})


@app.post("/api/system/cancel")
async def system_cancel(req: SystemExecuteRequest):
    _pending_plans.pop(req.plan_id, None)
    return {"status": "cancelled"}


@app.post("/api/speak")
async def speak(payload: dict):
    text = (payload or {}).get("text", "").strip()
    if not text:
        return JSONResponse({"audio_base64": None})
    audio_b64 = base64.b64encode(synthesize_speech(text)).decode("utf-8")
    return JSONResponse({"audio_base64": audio_b64})


@app.post("/api/voice-chat")
async def voice_chat(audio: UploadFile = File(...)):
    cleanup_old_messages()

    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        user_text = transcribe_audio(tmp_path)
        if not user_text:
            return JSONResponse(
                {"user_text": "", "reply_text": "I didn't catch that - try again.", "audio_base64": None}
            )

        reply_text = ask_llama(user_text)
        audio_bytes = synthesize_speech(reply_text)
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        return JSONResponse(
            {"user_text": user_text, "reply_text": reply_text, "audio_base64": audio_b64}
        )
    finally:
        os.remove(tmp_path)


@app.post("/api/reset")
async def reset_conversation():
    conversation_history[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return {"status": "reset"}


@app.get("/api/history")
async def get_history(q: str = ""):
    cleanup_old_messages()

    if not SUPABASE_AVAILABLE:
        items = list(_MEM_HISTORY)
        if q:
            ql = q.lower()
            items = [m for m in items if ql in m["content"].lower()]
        return {
            "messages": items,
            "retention_days": HISTORY_RETENTION_DAYS,
            "offline": True,
        }

    try:
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=HISTORY_RETENTION_DAYS)
        ).isoformat()

        query = (
            supabase.table("messages")
            .select("id, role, content, created_at")
            .gte("created_at", cutoff)
            .order("created_at", desc=False)
        )
        if q:
            query = query.ilike("content", f"%{q}%")

        rows = query.execute()
        return {
            "messages": rows.data,
            "retention_days": HISTORY_RETENTION_DAYS,
            "offline": False,
        }
    except Exception as e:
        print(f"[history] query failed ({e}) - serving in-memory fallback.")
        items = list(_MEM_HISTORY)
        if q:
            ql = q.lower()
            items = [m for m in items if ql in m["content"].lower()]
        return {
            "messages": items,
            "retention_days": HISTORY_RETENTION_DAYS,
            "offline": True,
        }


@app.get("/api/system-stats")
async def system_stats():
    """Real CPU / RAM / disk / network numbers for the HUD panels."""
    return get_stats(WORKSPACE_DIR)


@app.get("/api/memory")
async def get_memory():
    return {"facts": memory.facts, "summary": memory.summary}


@app.post("/api/memory/clear")
async def clear_memory():
    memory.clear()
    return {"status": "cleared"}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model": OLLAMA_MODEL,
        "search_model": SEARCH_MODEL or OLLAMA_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "installed_models": _installed_models(5),
        "remembered_facts": len(memory.facts),
        "workspace": WORKSPACE_DIR,
        "supabase": SUPABASE_AVAILABLE,
    }


# ----------------------------------------------------------------------------
# VISION ROUTES
# ----------------------------------------------------------------------------
@app.post("/api/vision/describe")
async def vision_describe(image: UploadFile = File(...)):
    img = await image.read()
    try:
        text = _vision_call(img, VISION_DESCRIBE_PROMPT)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

    _, audio_b64 = _vision_speak(text)
    save_message("assistant", "[vision] " + text)
    return JSONResponse({"ok": True, "text": text, "audio_base64": audio_b64})


@app.post("/api/vision/ocr")
async def vision_ocr(image: UploadFile = File(...)):
    img = await image.read()
    try:
        text = _vision_call(img, VISION_OCR_PROMPT)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})
    text = text.strip().strip('"').strip("'").strip()
    return JSONResponse({"ok": True, "text": text})


@app.post("/api/vision/ask")
async def vision_ask(image: UploadFile = File(...), question: str = Form(...)):
    img = await image.read()
    prompt = f"{VISION_QUESTION_PROMPT}\n\nUser's question: {question}"
    try:
        text = _vision_call(img, prompt)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

    _, audio_b64 = _vision_speak(text)
    return JSONResponse({"ok": True, "text": text, "audio_base64": audio_b64})


@app.post("/api/vision/ocr-to-folder")
async def vision_ocr_to_folder(image: UploadFile = File(...)):
    img = await image.read()
    try:
        raw = _vision_call(img, VISION_OCR_PROMPT)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return JSONResponse({"ok": False, "error": "No text was readable in the image.", "raw": raw})

    candidate = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", lines[0]).strip().rstrip(". ")
    if not candidate or len(candidate) > 100:
        return JSONResponse({"ok": False, "error": "Could not find a clean name to use.", "raw": raw})

    try:
        resolved = _safe_path(candidate)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e), "raw": raw})

    plan_id, description = create_plan("create_folder", resolved)
    return JSONResponse({
        "ok": True,
        "extracted_name": candidate,
        "plan_id": plan_id,
        "description": description,
        "target": resolved,
        "raw": raw,
    })


# Serve the frontend at http://localhost:8000/
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
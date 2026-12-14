"""
Powers — instant, no-LLM abilities for JARVIS (so they answer in milliseconds):

  * calculator ........ "what is 15 percent of 240", "square root of 144", "12 times 8"
  * timers/reminders .. "set a timer for 5 minutes", "remind me in 10 minutes to call mom"
  * volume / media .... "volume up", "mute", "set volume to 40", "pause the music", "next song"
  * open apps / sites . "open notepad", "open youtube", "play lo-fi on youtube"
  * screenshot ........ "take a screenshot"  (saved to <workspace>/Screenshots)
  * notes ............. "take a note buy milk", "read my notes"
  * status ............ "battery", "how is my system", "cpu usage"
  * lock screen, "what can you do"

Everything platform specific is an attribute (self.press_key, self.open_app ...)
so tests can replace it. Powers.handle(text) returns the reply string, or None
when the sentence isn't one of these commands.
"""

import ast
import datetime as _dt
import math
import operator
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from urllib.parse import quote_plus

# ----------------------------------------------------------------------------
# Calculator
# ----------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _eval_node(n):
    if isinstance(n, ast.Expression):
        return _eval_node(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        a, b = _eval_node(n.left), _eval_node(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_eval_node(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and len(n.args) == 1:
        return _FUNCS[n.func.id](_eval_node(n.args[0]))
    raise ValueError("unsupported")


def safe_eval(expr: str):
    return _eval_node(ast.parse(expr, mode="eval"))


_NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20,
              "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100, "thousand": 1000}


def _fmt_num(x) -> str:
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            raise ValueError("bad")
        if abs(x - round(x)) < 1e-9:
            x = int(round(x))
        else:
            return f"{x:,.4f}".rstrip("0").rstrip(".")
    return f"{x:,}"


def calc_answer(text: str):
    t = text.lower().strip().rstrip("?.!")
    t = re.sub(r"^(hey |ok |okay )?(jarvis |rayyan )?", "", t)
    m = re.match(r"^(?:what(?:'s| is| are)|how much is|calculate|compute|work out|solve|tell me)\s+(.*)$", t)
    explicit = bool(m)
    body = m.group(1) if m else t
    body = re.sub(r"^(?:the )?(?:answer to|result of)\s+", "", body)

    # percent forms
    pm = re.match(r"^([\d.,]+)\s*(?:%|percent|per cent)\s+of\s+([\d.,]+)$", body)
    if pm:
        a, b = float(pm.group(1).replace(",", "")), float(pm.group(2).replace(",", ""))
        return f"{_fmt_num(a)} percent of {_fmt_num(b)} is {_fmt_num(a * b / 100)}."
    sm = re.match(r"^(?:the )?square root of ([\d.,]+)$", body)
    if sm:
        v = float(sm.group(1).replace(",", ""))
        return f"The square root of {_fmt_num(v)} is {_fmt_num(math.sqrt(v))}."
    if re.match(r"^[\d.,]+ squared$", body):
        v = float(body.split()[0].replace(",", ""))
        return f"{_fmt_num(v)} squared is {_fmt_num(v * v)}."
    if re.match(r"^[\d.,]+ cubed$", body):
        v = float(body.split()[0].replace(",", ""))
        return f"{_fmt_num(v)} cubed is {_fmt_num(v ** 3)}."

    e = body
    for a, b in ((r"\bto the power of\b", "**"), (r"\bmultiplied by\b", "*"), (r"\bdivided by\b", "/"),
                 (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"), (r"\bover\b", "/"),
                 (r"\bmod(?:ulo)?\b", "%"), (r"\bx\b", "*"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3")):
        e = re.sub(a, b, e)
    e = re.sub(r"(\d),(\d{3})", r"\1\2", e)
    for w, v in _NUM_WORDS.items():
        e = re.sub(rf"\b{w}\b", str(v), e)
    e = e.replace("^", "**").replace("×", "*").replace("÷", "/")
    if not re.fullmatch(r"[\d\s.+\-*/%()]+|[\d\s.+\-*/%()a-z]*sqrt\([\d\s.+\-*/%()]+\)[\d\s.+\-*/%()]*", e):
        return None
    if not re.search(r"\d", e) or not re.search(r"[+\-*/%]|sqrt", e):
        return None
    if not explicit and not re.search(r"\d\s*[+\-*/x×÷^%]\s*\d|\b(plus|minus|times|divided|multiplied)\b", body):
        return None
    try:
        return f"That's {_fmt_num(safe_eval(e))}."
    except ZeroDivisionError:
        return "That would be dividing by zero, which isn't possible."
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Time parsing for timers
# ----------------------------------------------------------------------------
_UNIT = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}


def parse_duration(text: str):
    """'5 minutes', '1 hour and 30 minutes', 'half an hour', 'an hour' -> seconds or None"""
    t = text.lower()
    total = 0.0
    found = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?|an?|one|two|three|four|five|ten|fifteen|twenty|thirty)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b", t):
        if num in ("a", "an", "one"):
            n = 1
        elif num.isdigit() or re.fullmatch(r"\d+\.\d+", num):
            n = float(num)
        else:
            n = {"two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15,
                 "twenty": 20, "thirty": 30}[num]
        total += n * _UNIT[unit.rstrip("s")]
        found = True
    if re.search(r"half (?:an|a) hour", t):
        total += 1800
        found = True
    return int(total) if found and total > 0 else None


def parse_clock(text: str, now=None):
    """'at 5:30 pm' / 'at 17:45' -> seconds from now, or None"""
    now = now or _dt.datetime.now()
    m = re.search(r"\bat (\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", text.lower())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    ap = (m.group(3) or "").replace(".", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return None
    target = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    if target <= now:
        target += _dt.timedelta(days=1)
    return int((target - now).total_seconds())


def human_duration(sec: int) -> str:
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    parts = []
    if h:
        parts.append(f"{h} hour{'s' if h != 1 else ''}")
    if m:
        parts.append(f"{m} minute{'s' if m != 1 else ''}")
    if s and not h:
        parts.append(f"{s} second{'s' if s != 1 else ''}")
    return " and ".join(parts) or "0 seconds"


# ----------------------------------------------------------------------------
# Platform helpers
# ----------------------------------------------------------------------------
_APPS_WIN = {
    "notepad": "notepad", "calculator": "calc", "paint": "mspaint", "file explorer": "explorer",
    "explorer": "explorer", "task manager": "taskmgr", "command prompt": "cmd", "cmd": "cmd",
    "terminal": "wt", "powershell": "powershell", "settings": "ms-settings:", "word": "winword",
    "excel": "excel", "powerpoint": "powerpnt", "chrome": "chrome", "edge": "msedge",
    "firefox": "firefox", "spotify": "spotify", "vs code": "code", "vscode": "code",
    "visual studio code": "code", "snipping tool": "snippingtool", "clock": "ms-clock:",
    "camera": "microsoft.windows.camera:", "store": "ms-windows-store:", "discord": "discord",
    "steam": "steam", "whatsapp": "whatsapp:", "teams": "msteams:", "outlook": "outlook",
}
_SITES = {
    "youtube": "https://www.youtube.com", "google": "https://www.google.com",
    "gmail": "https://mail.google.com", "github": "https://github.com",
    "twitter": "https://x.com", "x": "https://x.com", "facebook": "https://www.facebook.com",
    "instagram": "https://www.instagram.com", "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com", "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com", "wikipedia": "https://www.wikipedia.org",
    "maps": "https://maps.google.com", "google maps": "https://maps.google.com",
    "drive": "https://drive.google.com", "google drive": "https://drive.google.com",
    "chatgpt": "https://chatgpt.com", "whatsapp web": "https://web.whatsapp.com",
    "stack overflow": "https://stackoverflow.com", "stackoverflow": "https://stackoverflow.com",
    "twitch": "https://www.twitch.tv", "spotify web": "https://open.spotify.com",
}


def _default_press_key(name: str, times: int = 1):
    """name in: vol_up vol_down mute play_pause next prev"""
    codes = {"vol_up": 0xAF, "vol_down": 0xAE, "mute": 0xAD, "next": 0xB0, "prev": 0xB1, "play_pause": 0xB3}
    code = codes[name]
    if sys.platform.startswith("win"):
        import ctypes
        for _ in range(times):
            ctypes.windll.user32.keybd_event(code, 0, 0, 0)
            ctypes.windll.user32.keybd_event(code, 0, 2, 0)
            time.sleep(0.01)
    elif sys.platform == "darwin":
        if name in ("vol_up", "vol_down"):
            for _ in range(times):
                d = "+" if name == "vol_up" else "-"
                subprocess.run(["osascript", "-e",
                                f"set volume output volume ((output volume of (get volume settings)) {d} 6)"])
        elif name == "mute":
            subprocess.run(["osascript", "-e", "set volume output muted not (output muted of (get volume settings))"])
    else:
        if name in ("vol_up", "vol_down"):
            for _ in range(times):
                subprocess.run(["amixer", "-q", "sset", "Master", "2%" + ("+" if name == "vol_up" else "-")])
        elif name == "mute":
            subprocess.run(["amixer", "-q", "sset", "Master", "toggle"])
        else:
            m = {"next": "next", "prev": "previous", "play_pause": "play-pause"}[name]
            subprocess.run(["playerctl", m])


def _default_open_app(name: str) -> bool:
    if sys.platform.startswith("win"):
        subprocess.Popen(["cmd", "/c", "start", "", name], shell=False)
        return True
    if sys.platform == "darwin":
        return subprocess.run(["open", "-a", name]).returncode == 0
    subprocess.Popen([name])
    return True


def _default_open_url(url: str) -> bool:
    return webbrowser.open(url)


def _default_screenshot(path: str) -> str:
    from PIL import ImageGrab
    ImageGrab.grab().save(path)
    return path


def _default_lock():
    if sys.platform.startswith("win"):
        import ctypes
        ctypes.windll.user32.LockWorkStation()
    elif sys.platform == "darwin":
        subprocess.run(["pmset", "displaysleepnow"])
    else:
        subprocess.run(["loginctl", "lock-session"])


# ----------------------------------------------------------------------------
class Powers:
    def __init__(self, workspace: str, notify_cb=None, stats_fn=None):
        self.workspace = workspace
        self.notify = notify_cb or (lambda msg: None)
        self.stats_fn = stats_fn
        self.press_key = _default_press_key
        self.open_app = _default_open_app
        self.open_url = _default_open_url
        self.screenshot = _default_screenshot
        self.lock = _default_lock
        self._timers = {}          # id -> dict(label, due, thread)
        self._next_id = 1
        self._lock = threading.Lock()

    # ---- entry ----
    def handle(self, text: str):
        t = " ".join(text.lower().strip().split()).rstrip("?.!,")
        t = re.sub(r"^(?:hey |ok |okay |please |can you |could you |will you )+", "", t)
        t = re.sub(r"^(?:jarvis|rayyan)[, ]+", "", t)
        t = re.sub(r"\s+(?:please|for me)$", "", t)
        for fn in (self._help, self._timer, self._volume, self._media, self._screenshot_cmd,
                   self._notes, self._status, self._lock_cmd, self._play_youtube,
                   self._open, self._math):
            try:
                r = fn(t, text)
            except Exception as e:
                r = f"Sorry, that didn't work: {str(e)[:80]}"
            if r:
                return r
        return None

    # ---- help ----
    def _help(self, t, raw):
        if re.search(r"\bwhat (?:can|do) you (?:do|know how to do)\b|\bwhat are your (?:powers|abilities|skills|features)\b|\bhelp me with what\b", t):
            return ("I can chat, search the web and summarize it, remember things about you, and describe what the camera sees. "
                    "I can also do math, set timers and reminders, control the volume and music, open apps and websites, "
                    "play things on YouTube, take screenshots, keep notes, report battery and system status, and manage your files.")
        return None

    # ---- math ----
    def _math(self, t, raw):
        return calc_answer(t)

    # ---- timers ----
    def _timer(self, t, raw):
        if re.search(r"\b(?:cancel|stop|clear|delete)\b.*\b(?:timers?|reminders?|alarms?)\b", t):
            n = self.cancel_all()
            return f"Cancelled {n} timer{'s' if n != 1 else ''}." if n else "You don't have any timers running."
        if re.search(r"\b(?:list|what|which|any|how many)\b.*\b(?:timers?|reminders?|alarms?)\b", t) and not re.search(r"\b(?:set|start)\b", t):
            items = self.list_timers()
            if not items:
                return "You have no timers or reminders running."
            return "You have " + "; ".join(f"{lbl} in {human_duration(rem)}" for lbl, rem in items) + "."

        is_remind = bool(re.search(r"\bremind me\b", t))
        is_timer = bool(re.search(r"\b(?:set|start|create|make)\b.*\b(?:timer|alarm|reminder)\b|\btimer for\b|\bwake me\b", t))
        if not (is_remind or is_timer):
            return None
        sec = parse_duration(t)
        if sec is None:
            sec = parse_clock(t)
        if sec is None:
            return "For how long? Say something like, set a timer for five minutes." if is_timer else \
                   "When should I remind you? Say something like, remind me in ten minutes to stretch."
        label = ""
        m = re.search(r"\bto (.+?)(?:\s+(?:in|at|after)\s+\d.*)?$", t) if is_remind else None
        if m:
            label = m.group(1).strip()
            label = re.sub(r"\s+(?:in|after)\s+(?:an?|\d+|half).*$", "", label).strip()
        m2 = re.search(r"\b(?:timer|alarm) (?:called|named|for) ([a-z ]+?)(?:\s+(?:for|in)\s+\d|$)", t)
        if not label and m2 and not re.search(r"\d", m2.group(1)):
            label = m2.group(1).strip()
        tid = self.add_timer(sec, label)
        what = f" to {label}" if label else ""
        if is_remind:
            return f"Okay, I'll remind you{what} in {human_duration(sec)}."
        return f"Timer set for {human_duration(sec)}."

    def add_timer(self, seconds: int, label: str = "") -> int:
        with self._lock:
            tid = self._next_id
            self._next_id += 1
            name = label or "timer"
            msg = f"Reminder: {label}." if label else "Your timer is done."
            th = threading.Timer(seconds, self._fire, args=(tid, msg))
            th.daemon = True
            self._timers[tid] = {"label": name, "due": time.time() + seconds, "thread": th}
            th.start()
            return tid

    def _fire(self, tid, msg):
        with self._lock:
            self._timers.pop(tid, None)
        try:
            self.notify(msg)
        except Exception as e:
            print(f"[timer] notify failed: {e}")

    def list_timers(self):
        with self._lock:
            return [(v["label"], max(0, int(v["due"] - time.time()))) for v in self._timers.values()]

    def cancel_all(self) -> int:
        with self._lock:
            n = len(self._timers)
            for v in self._timers.values():
                v["thread"].cancel()
            self._timers.clear()
            return n

    # ---- volume ----
    def _volume(self, t, raw):
        m = re.search(r"\b(?:set |change |put )?(?:the )?(?:volume|sound)(?: level)? (?:to|at) (\d{1,3})(?:\s*(?:%|percent))?", t)
        if m:
            lvl = max(0, min(100, int(m.group(1))))
            self.press_key("vol_down", 50)
            self.press_key("vol_up", round(lvl / 2))
            return f"Volume set to about {lvl} percent."
        if re.search(r"\bunmute\b|\bmute\b", t) and not re.search(r"\bmute (?:the )?(?:mic|microphone)\b", t):
            self.press_key("mute")
            return "Done, toggled mute."
        if re.search(r"\b(?:volume|sound)\b.*\b(?:up|higher|louder|increase)\b|\b(?:turn|pump|crank) (?:it )?up\b|\blouder\b|\b(?:increase|raise) (?:the )?(?:volume|sound)\b", t):
            self.press_key("vol_up", 5)
            return "Volume up."
        if re.search(r"\b(?:volume|sound)\b.*\b(?:down|lower|quieter|decrease)\b|\b(?:turn|bring) (?:it )?down\b|\bquieter\b|\b(?:decrease|lower|reduce) (?:the )?(?:volume|sound)\b", t):
            self.press_key("vol_down", 5)
            return "Volume down."
        if re.search(r"\bmax(?:imum)? volume\b|\bfull volume\b", t):
            self.press_key("vol_up", 50)
            return "Volume at maximum."
        return None

    # ---- media ----
    def _media(self, t, raw):
        if re.search(r"\b(?:next|skip)\b.*\b(?:song|track|music)\b|^(?:next|skip)(?: it)?$|\bskip this\b", t):
            self.press_key("next")
            return "Skipping to the next track."
        if re.search(r"\b(?:previous|last|go back)\b.*\b(?:song|track)\b|^previous$", t):
            self.press_key("prev")
            return "Going back to the previous track."
        if re.search(r"^(?:pause|resume|play|stop)(?: the)?(?: (?:music|song|video|media|playback|it))?$|\b(?:pause|resume) (?:the )?(?:music|song|video|media|playback)\b|\bplay (?:the )?(?:music|song)\b$|\bstop (?:the )?(?:music|song)\b", t):
            self.press_key("play_pause")
            return "Okay."
        return None

    # ---- screenshot ----
    def _screenshot_cmd(self, t, raw):
        if not re.search(r"\b(?:take|capture|grab|make)\b.*\b(?:screenshot|screen shot|screen capture)\b|^screenshot$", t):
            return None
        folder = os.path.join(self.workspace, "Screenshots")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "screenshot_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".png")
        self.screenshot(path)
        return "Screenshot saved in your Screenshots folder."

    # ---- notes ----
    def _notes_path(self):
        os.makedirs(self.workspace, exist_ok=True)
        return os.path.join(self.workspace, "notes.txt")

    def _notes(self, t, raw):
        if re.search(r"\b(?:read|show|what(?:'s| is| are)) (?:me )?(?:my |the )?notes\b|\bwhat did i (?:note|write down)\b", t):
            p = self._notes_path()
            if not os.path.exists(p):
                return "You don't have any notes yet."
            lines = [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
            if not lines:
                return "You don't have any notes yet."
            last = [re.sub(r"^\[[^\]]+\]\s*", "", l) for l in lines[-5:]]
            return f"You have {len(lines)} note{'s' if len(lines) != 1 else ''}. Latest: " + ". ".join(last) + "."
        if re.search(r"\b(?:clear|delete|erase) (?:all )?(?:my )?notes\b", t):
            p = self._notes_path()
            if os.path.exists(p):
                os.remove(p)
            return "Okay, I've cleared your notes."
        m = re.match(r"^(?:take|make|add|write|save|jot)(?: down)? (?:a )?note(?: that| to self)?[:,]? (.+)$", t) or \
            re.match(r"^note(?: down)?(?: that)?[:,]? (.+)$", t) or \
            re.match(r"^(?:write|jot) (?:this )?down[:,]? (.+)$", t)
        if m:
            note = m.group(1).strip()
            if note:
                with open(self._notes_path(), "a", encoding="utf-8") as f:
                    f.write(f"[{_dt.datetime.now():%Y-%m-%d %H:%M}] {note}\n")
                return "Noted."
        return None

    # ---- status ----
    def _status(self, t, raw):
        if re.search(r"\bbattery\b|\bcharging\b|\bpower left\b", t):
            try:
                import psutil
                b = psutil.sensors_battery()
            except Exception:
                b = None
            if not b:
                return "I can't detect a battery. This looks like a desktop."
            state = "charging" if b.power_plugged else "on battery"
            return f"Battery is at {int(b.percent)} percent and {state}."
        if re.search(r"\b(?:cpu|processor|ram|memory|disk|storage|system|computer|laptop|pc)\b.*\b(?:usage|status|doing|health|load|used|running|space|left)\b|\bhow(?:'s| is) (?:my )?(?:system|computer|laptop|pc)\b|\bsystem (?:status|stats|report)\b|\bhow much (?:ram|memory|disk|storage)\b", t):
            if not self.stats_fn:
                return None
            s = self.stats_fn()
            gb = lambda b: b / (1024 ** 3)
            return (f"CPU is at {int(s['cpu_percent'])} percent. "
                    f"Memory is {int(s['ram_percent'])} percent used, {gb(s['ram_used']):.1f} of {gb(s['ram_total']):.1f} gigabytes. "
                    f"Disk is {int(s['disk_percent'])} percent full, {gb(s['disk_free']):.0f} gigabytes free.")
        return None

    # ---- lock ----
    def _lock_cmd(self, t, raw):
        if re.search(r"\block (?:my |the )?(?:screen|computer|laptop|pc|workstation)\b|^lock (?:it|up)$", t):
            self.lock()
            return "Locking the screen."
        return None

    # ---- youtube ----
    def _play_youtube(self, t, raw):
        m = re.match(r"^(?:play|watch|search)\s+(.+?)\s+(?:on|in|at)\s+youtube$", t) or \
            re.match(r"^(?:youtube|search youtube for|search on youtube for)\s+(.+)$", t) or \
            re.match(r"^play\s+(.+?)\s+(?:on|from) spotify$", t)
        if not m:
            return None
        q = m.group(1).strip()
        if "spotify" in t:
            self.open_url("https://open.spotify.com/search/" + quote_plus(q))
            return f"Searching Spotify for {q}."
        self.open_url("https://www.youtube.com/results?search_query=" + quote_plus(q))
        return f"Opening YouTube results for {q}."

    # ---- open apps / sites ----
    def _open(self, t, raw):
        m = re.match(r"^(?:open|launch|start|run|go to|take me to|bring up|fire up)\s+(?:the |my )?(.+?)(?:\s+(?:app|application|website|site|page|program))?$", t)
        if not m:
            return None
        target = m.group(1).strip()
        dm = re.fullmatch(r"(?:https?://)?((?:[a-z0-9-]+\.)+(?:com|org|net|io|ai|dev|co|edu|gov|in|uk|app|me|tv))(?:/\S*)?", target.replace(" dot ", "."))
        if dm:
            url = target.replace(" dot ", ".")
            self.open_url(url if url.startswith("http") else "https://" + url)
            return f"Opening {dm.group(1)}."
        # file/folder requests belong to the confirmed file-action flow
        if re.search(r"\b(?:folder|file|directory|desktop|documents|downloads|pictures|drive [a-z]:)\b|[\\/]|\.\w{2,4}$", target) \
                and target not in _SITES and target not in _APPS_WIN:
            return None
        if target in _SITES:
            self.open_url(_SITES[target])
            return f"Opening {target}."
        if target in _APPS_WIN:
            self.open_app(_APPS_WIN[target])
            return f"Opening {target}."
        if len(target.split()) <= 2 and re.fullmatch(r"[a-z0-9 ]+", target):
            self.open_app(target)
            return f"Trying to open {target}."
        return None

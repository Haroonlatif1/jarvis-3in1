"""
JARVIS "smarts": memory, intent helpers and text-ranking utilities.

Everything here is plain Python (no heavy dependencies) so it is fast and easy
to test. main.py wires it into the voice pipeline.

  * Memory            - facts about the user + a rolling summary of old chat,
                        saved to disk so JARVIS remembers across restarts.
  * extract_facts     - picks up "my name is...", "I live in...", "I like..."
  * parse_memory_command - "remember that...", "forget...", "what do you know about me"
  * quick_answer      - time/date answered instantly from the system clock
  * auto_search_query - decides when a question needs live web info
  * select_relevant   - keeps only the page paragraphs that matter for a query
  * recall_notes      - digs up relevant older messages ("what did we talk about")
  * match_installed   - picks the best installed Ollama model from a preference list
"""

import datetime
import json
import os
import re
import threading

# ----------------------------------------------------------------------------
# Keywords
# ----------------------------------------------------------------------------
_STOP = set(
    "a an the of in on at to for and or is are was were be been being what who whom whose "
    "which when where why how do does did can could would should will shall may might must "
    "i you he she it we they me my your his her its our their this that these those with "
    "about from into over under than then so very just tell please search google look up "
    "find top best most more any some many much there here as by out if not no yes also "
    "jarvis hey ok okay give show want need know like get".split()
)


def keywords(text: str):
    words = re.findall(r"[a-z0-9][a-z0-9'\-]*", (text or "").lower())
    return [w for w in words if w not in _STOP and len(w) > 1]


# ----------------------------------------------------------------------------
# Memory store
# ----------------------------------------------------------------------------
_SLOT_PREFIXES = (
    "The user's name is",
    "The user lives in",
    "The user is from",
    "The user works",
)


class Memory:
    MAX_FACTS = 60

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self.facts = []
        self.summary = ""
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.facts = [x for x in d.get("facts", []) if isinstance(x, str)]
            self.summary = d.get("summary", "") or ""
        except Exception:
            pass

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"facts": self.facts, "summary": self.summary}, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except Exception as e:
            print(f"[memory] could not save: {e}")

    def add_fact(self, text: str) -> bool:
        text = (text or "").strip().rstrip(".")
        if not text:
            return False
        with self._lock:
            low = text.lower()
            if any(low == f.lower() for f in self.facts):
                return False
            for p in _SLOT_PREFIXES:           # a new name/home replaces the old one
                if text.startswith(p):
                    self.facts = [f for f in self.facts if not f.startswith(p)]
            self.facts.append(text)
            self.facts = self.facts[-self.MAX_FACTS:]
            self._save()
            return True

    def forget(self, keyword: str) -> int:
        kws = keywords(keyword) or [keyword.lower().strip()]
        with self._lock:
            keep = [f for f in self.facts if not any(k in f.lower() for k in kws)]
            n = len(self.facts) - len(keep)
            if n:
                self.facts = keep
                self._save()
            return n

    def clear(self):
        with self._lock:
            self.facts = []
            self.summary = ""
            self._save()

    def set_summary(self, text: str):
        with self._lock:
            self.summary = (text or "").strip()
            self._save()

    def facts_text(self) -> str:
        with self._lock:
            return "\n".join("- " + f for f in self.facts)


# ----------------------------------------------------------------------------
# Fact extraction + memory commands
# ----------------------------------------------------------------------------
_NAME_RE = re.compile(r"\bmy name(?:'s| is)\s+([A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+)?)", re.I)
_CALLME_RE = re.compile(r"\bcall me\s+([A-Za-z][A-Za-z'\-]{1,24})", re.I)
_LIVE_RE = re.compile(r"\bi (?:live|stay|reside) in\s+([^.,!?;]{2,40})", re.I)
_FROM_RE = re.compile(r"\bi(?:'m| am) from\s+([^.,!?;]{2,40})", re.I)
_WORK_RE = re.compile(r"\bi work (as|at|for|in)\s+([^.,!?;]{2,50})", re.I)
_LIKE_RE = re.compile(r"\bi (?:really |absolutely )?(like|love|enjoy|prefer|hate|dislike)\s+([^.,!?;]{2,50})", re.I)
_FAV_RE = re.compile(r"\bmy favou?rite ([a-z ]{2,25}?) (?:is|are)\s+([^.,!?;]{2,40})", re.I)

_NAME_STOP = {"and", "but", "i", "is", "so", "the", "a", "an", "from", "in", "my", "not", "also", "then"}


def extract_facts(text: str):
    t = (text or "").strip()
    facts = []

    m = _NAME_RE.search(t)
    if m:
        words = m.group(1).split()
        name = [words[0]]
        if len(words) > 1 and words[1][0].isupper() and words[1].lower() not in _NAME_STOP:
            name.append(words[1])
        facts.append("The user's name is " + " ".join(name))

    m = _CALLME_RE.search(t)
    if m and m.group(1).lower() not in _NAME_STOP:
        facts.append("The user likes to be called " + m.group(1))

    m = _LIVE_RE.search(t)
    if m:
        facts.append("The user lives in " + m.group(1).strip())
    m = _FROM_RE.search(t)
    if m:
        facts.append("The user is from " + m.group(1).strip())
    m = _WORK_RE.search(t)
    if m:
        facts.append(f"The user works {m.group(1).lower()} " + m.group(2).strip())

    m = _FAV_RE.search(t)
    if m:
        facts.append(f"The user's favorite {m.group(1).strip()} is {m.group(2).strip()}")

    m = _LIKE_RE.search(t)
    if m:
        obj = m.group(2).strip()
        first = obj.split()[0].lower()
        if first not in {"it", "that", "this", "you", "when", "how", "to", "the", "what", "your"} and len(obj) > 2:
            verb = m.group(1).lower()
            facts.append(f"The user {verb}s {obj}" if verb in ("like", "love", "enjoy", "prefer") else f"The user {verb}s {obj}")
    return facts


def _strip_prefix(t: str) -> str:
    t = re.sub(r"^(?:hey\s+|ok\s+|okay\s+)?(?:jarvis|jervis|javis)[,\s]+", "", t.strip(), flags=re.I)
    t = re.sub(r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+)", "", t, flags=re.I)
    return t.strip()


def parse_memory_command(text: str):
    """Returns ("remember", fact) / ("forget", what) / ("forget_all", None) /
    ("recall", None) or None."""
    t = _strip_prefix(text)
    if re.match(r"^forget\s+(?:everything|all|all of it)\b", t, re.I):
        return ("forget_all", None)
    m = re.match(r"^remember(?:\s+that)?\s+(.{3,})$", t, re.I)
    if m:
        return ("remember", m.group(1).strip().rstrip("."))
    m = re.match(r"^forget\s+(?:that\s+|about\s+)?(.{2,})$", t, re.I)
    if m:
        return ("forget", m.group(1).strip().rstrip("."))
    if re.search(r"\bwhat (?:do|can) you (?:remember|know) about me\b|\bwhat do you remember\b|\bwhat have you (?:learned|remembered) about me\b", t, re.I):
        return ("recall", None)
    return None


# ----------------------------------------------------------------------------
# Instant answers (no model needed)
# ----------------------------------------------------------------------------
def quick_answer(text: str):
    t = _strip_prefix(text).lower().rstrip("?.! ")
    if len(t.split()) > 8:
        return None
    now = datetime.datetime.now()
    if re.search(r"\bwhat(?:'s| is)? (?:the )?(?:current )?time\b|\bwhat time is it\b|\btell me the time\b|\bcurrent time\b", t):
        return "It's " + now.strftime("%I:%M %p").lstrip("0") + "."
    if re.search(r"\bwhat day is (?:it|today)\b|\btoday'?s date\b|\bwhat(?:'s| is) (?:the |today'?s )?date\b|\bwhat(?:'s| is) today\b", t):
        return "Today is " + now.strftime("%A, %B ") + str(now.day) + now.strftime(", %Y") + "."
    return None


# ----------------------------------------------------------------------------
# Auto web search: does this question need live information?
# ----------------------------------------------------------------------------
_WEB_HINT = re.compile(
    r"\b(latest|newest|recent(?:ly)?|current(?:ly)?|today'?s|tonight|tomorrow|yesterday|right now|"
    r"this (?:week|month|year|weekend)|news|headlines?|price of|prices?|how much (?:is|does|do|are|will)|"
    r"cost of|weather|forecast|temperature|scores?|who won|stocks?|share price|exchange rate|"
    r"release date|trending|top \d+|top (?:ten|five|three|twenty|fifty|hundred)|best \d+|"
    r"rankings?|ranked|near me|open now|20(?:2[4-9]|3\d))\b"
    r"|\bwho(?:'s| is) the (?:current |new |present )?(?:president|prime minister|ceo|king|queen|leader|chairman|champion|richest|owner)\b"
    r"|\bwhen (?:is|does|will|did) .{0,40}\b(?:release|come out|launch|start|begin)\b",
    re.I,
)
_NOT_WEB = re.compile(
    r"\b(my|your|yourself|remember|forget|folder|folders|file|files|directory|camera|microphone|"
    r"volume|brightness|delete|create|open|close)\b",
    re.I,
)


def auto_search_query(text: str):
    t = _strip_prefix(text)
    if len(t.split()) < 3 or _NOT_WEB.search(t):
        return None
    if not _WEB_HINT.search(t):
        return None
    q = re.sub(r"^(?:tell me|show me|give me|i want to know|i'd like to know|do you know)\s+", "", t, flags=re.I)
    q = re.sub(r"[?.!\s]+$", "", q).strip()
    return q or None


# ----------------------------------------------------------------------------
# Relevance ranking for page text
# ----------------------------------------------------------------------------
def select_relevant(blocks, query: str, max_chars: int) -> str:
    """Pick the paragraphs most related to `query`, keep them in page order,
    and stop at max_chars. Falls back to the start of the page."""
    blocks = [re.sub(r"\s+", " ", b).strip() for b in blocks]
    blocks = [b for b in blocks if len(b) >= 25]
    if not blocks:
        return ""
    kws = {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in keywords(query)}
    scored = []
    for i, b in enumerate(blocks):
        low = b.lower()
        hits = sum(1 for w in kws if w in low)
        score = hits * 3
        if hits:                    # detail bonuses only count for on-topic text
            score += (1 if re.search(r"\d", b) else 0) + (0.5 if 60 <= len(b) <= 420 else 0)
        if i < 3:
            score += 0.75          # page intros are usually informative
        scored.append((score, i, b))
    picked, total = [], 0
    for score, i, b in sorted(scored, key=lambda x: (-x[0], x[1])):
        if total >= max_chars:
            break
        if score <= 0.8 and picked:
            continue
        if picked and max_chars - total < 80:
            break
        piece = b[: max(0, max_chars - total)]
        picked.append((i, piece))
        total += len(piece) + 1
    picked.sort()
    return " ".join(p for _, p in picked)


# ----------------------------------------------------------------------------
# Recall older messages
# ----------------------------------------------------------------------------
_RECALL_TRIGGER = re.compile(
    r"\b(remember|earlier|before|last time|yesterday|we (?:talked|spoke|discussed)|you (?:said|told|mentioned)|"
    r"i (?:told|asked|said|mentioned)|previous(?:ly)?|last (?:night|week)|the other day)\b",
    re.I,
)


def recall_notes(pool, user_text: str, n: int = 5) -> str:
    if not _RECALL_TRIGGER.search(user_text or ""):
        return ""
    kws = set(keywords(re.sub(_RECALL_TRIGGER, " ", user_text)))
    if not kws:
        return ""
    scored = []
    for idx, m in enumerate(pool):
        content = m.get("content", "")
        if not content or content.strip() == (user_text or "").strip():
            continue
        low = content.lower()
        hits = sum(1 for w in kws if w in low)
        if hits:
            scored.append((hits, idx, m))
    if not scored:
        return ""
    top = sorted(scored, key=lambda x: (-x[0], -x[1]))[:n]
    top.sort(key=lambda x: x[1])
    lines = []
    for _, _, m in top:
        stamp = (m.get("created_at") or "")[:10]
        lines.append(f"[{stamp}] {m.get('role')}: {m.get('content', '')[:240]}")
    return "Relevant earlier messages from past conversations (use them if they help):\n" + "\n".join(lines)


# ----------------------------------------------------------------------------
# Installed-model matching
# ----------------------------------------------------------------------------
def match_installed(names, prefs, loose: bool = False):
    """Return the first installed model name matching a preference list.
    loose=True also accepts any tag of a base name (e.g. 'llava' -> 'llava:7b')."""
    for pref in prefs:
        for n in names:
            if n == pref or n == pref + ":latest":
                return n
        if loose:
            base = pref.split(":")[0]
            for n in names:
                if n.split(":")[0] == base or n.startswith(base):
                    return n
    return None


def fact_to_second_person(fact: str) -> str:
    """'The user's name is X' -> 'Your name is X' (for speaking it back)."""
    f = fact.strip().rstrip(".")
    rules = [
        (r"^The user's ", "Your "),
        (r"^The user asked you to remember: ", "You asked me to remember: "),
        (r"^The user lives in ", "You live in "),
        (r"^The user is from ", "You're from "),
        (r"^The user works ", "You work "),
        (r"^The user likes to be called ", "You like to be called "),
        (r"^The user (likes|loves|enjoys|prefers|hates|dislikes) ", lambda m: "You " + m.group(1)[:-1] + " "),
        (r"^The user ", "You "),
    ]
    for pat, rep in rules:
        new = re.sub(pat, rep, f, count=1)
        if new != f:
            return new
    return f

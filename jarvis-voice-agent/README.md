# Local Voice Agent (Jarvis-style) — 100% Offline

**Stack:** Llama 3.2 (Ollama) + faster-whisper (speech-to-text) + Piper (natural offline text-to-speech) + a browser front end.

Once set up, nothing here needs the internet. No API keys, no cloud costs.

```
Browser mic  --audio-->  FastAPI backend  --text-->  Ollama (Llama 3.2)
                              |                              |
                         faster-whisper                    reply
                              |                              |
                          Piper TTS  <----------------------- 
                              |
                        audio back to browser
```

---

## A note on "100% offline"

The **voice/AI pipeline** (Whisper, Ollama/Llama 3.2, Piper) runs entirely on your machine with **zero internet needed** — that hasn't changed.

The **3D engine (Three.js)** was briefly loaded from a CDN, but that got blocked on your machine's network/firewall, so it's now **bundled locally** in `frontend/vendor/three/` — no CDN dependency at all for the 3D visuals to function.

The only thing that still touches the internet is the **background photo** (from Unsplash, for atmosphere). If that ever fails to load too, it just gracefully falls back to a plain dark background — nothing breaks.

---

## Step 1 — Confirm Ollama is running

You said you already have `llama3.2` running via cmd. Two things to check:

1. Ollama runs a **background API server** on `http://localhost:11434` automatically whenever Ollama is installed and running (the little llama icon in your system tray) — you don't need to keep the `ollama run llama3.2` cmd window open, just Ollama itself.
2. Verify the model is pulled:
   ```
   ollama list
   ```
   You should see `llama3.2` in the list. If not: `ollama pull llama3.2`

Test the API directly (optional sanity check) — open PowerShell:
```powershell
curl http://localhost:11434/api/tags
```
If this returns JSON, you're good.

---

## Step 2 — Install Python

You need **Python 3.10+**. Check with:
```powershell
python --version
```
If missing, get it from https://www.python.org/downloads/ (check "Add Python to PATH" during install).

---

## Step 3 — Set up the project

1. Unzip/place the `jarvis-voice-agent` folder wherever you like, e.g. `C:\Users\<you>\jarvis-voice-agent`
2. Open PowerShell in that folder and create a virtual environment:
   ```powershell
   cd backend
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   This installs FastAPI, faster-whisper, and piper-tts. First install takes a few minutes.

> `faster-whisper` will auto-download the Whisper "base" model (~140MB) from Hugging Face the **first time you run the backend**. After that first download it's cached locally and works fully offline. If your machine truly has zero internet ever, let me know and I'll give you the manual offline-cache steps instead.

---

## Step 4 — Download the Piper voice (natural TTS)

Piper voice models are free `.onnx` files. Download **both** of these files and put them in `backend/voices/`:

- https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
- https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

Your folder should look like:
```
backend/
  voices/
    en_US-lessac-medium.onnx
    en_US-lessac-medium.onnx.json
```

This is a clear, natural-sounding male US English voice ("lessac"). Piper has dozens of free voices (different accents/genders) — browse them all at:
https://huggingface.co/rhasspy/piper-voices/tree/main/en

To switch voices later, just download a different pair of files and update `PIPER_MODEL_PATH` / `PIPER_CONFIG_PATH` in `backend/main.py`.

---

## Step 4b — Chat history setup (Supabase, free tier)

This gives Jarvis persistent memory across restarts (last 7 days) and a browsable History panel. This is the one piece that needs internet — Whisper/Ollama/Piper stay fully offline.

**1. Create the project**
1. Go to https://supabase.com and sign up (free).
2. Click **New project**. Pick any name/region, set a database password (save it somewhere), and click **Create new project**. Wait ~1-2 minutes for it to provision.

**2. Create the messages table**
1. In your project, open the **SQL Editor** (left sidebar).
2. Paste this and click **Run**:
   ```sql
   create table messages (
     id bigint generated always as identity primary key,
     role text not null check (role in ('user', 'assistant')),
     content text not null,
     created_at timestamptz not null default now()
   );

   create index idx_messages_created_at on messages (created_at);

   alter table messages enable row level security;
   ```
   (We enable Row Level Security with no public policies on purpose — only the secret `service_role` key our backend uses can touch this table, nothing else can, even if someone got your project URL.)

**3. Get your credentials**
1. Go to **Project Settings** (gear icon) → **API**.
2. Copy the **Project URL**.
3. Copy the **`service_role`** secret key (⚠️ NOT the `anon` public key — the service_role key is what lets the backend read/write freely; never paste this into any frontend code, only the backend `.env` file below).

**4. Configure the backend**
1. In `backend/`, copy `.env.example` to a new file named exactly `.env`
2. Fill it in:
   ```
   SUPABASE_URL=https://your-project-id.supabase.co
   SUPABASE_SERVICE_KEY=your-service-role-key-here
   ```
3. Save it. `main.py` loads this automatically on startup.

That's it — every conversation turn now gets written to Supabase, anything older than 7 days is deleted automatically (checked on every request, plus once at startup), and Jarvis reloads the last 7 days of context into memory whenever you restart `main.py`.

---

## Step 5 — Run the backend

Still inside `backend/` with the venv active:
```powershell
python main.py
```
You should see:
```
Loading Whisper model (speech-to-text)...
Whisper loaded.
Loading Piper voice (text-to-speech)...
Piper loaded.
```
Leave this window open — it's your server.

---

## Step 6 — Open your Jarvis

Go to **http://localhost:8000** in Chrome or Edge.

The frontend is now a full system-monitor HUD: a 3D core in the center, with live (simulated/browser-derived) stats panels on either side — chronometer, CPU/RAM/disk, render performance, network, uptime. All of that is cosmetic flavor computed in the browser; it doesn't touch your backend.

You'll see an "Initialize System" screen first — click it once to grant microphone access (this also lets the browser start listening continuously so it can catch the wake word and detect interruptions).

- **Say "Hey Rayyan"** → wake word. Jarvis starts listening automatically, no tap needed. (See "Wake word" below for how this works and how to change the phrase.)
- **Tap the 3D core** → also starts listening, same as the wake word.
- **Just talk, then pause** → it auto-detects your pause and sends what you said — no need to tap again (voice activity detection / automatic silence detection).
- **Tap the core anytime** → interrupts whatever Jarvis is doing (thinking or speaking) and starts listening again immediately.
- **Start talking while Jarvis is speaking** → it auto-detects your voice and interrupts itself, just like a real conversation. No tap needed.
- Jarvis **streams** its reply: it starts speaking the first sentence while Llama is still generating the rest of the answer, instead of waiting for the whole thing. The captions fill in live as it goes.
- **Transcript** / **History** buttons (bottom controls) → open a slide-out side panel with two tabs: the current session's log, and the last 7 days from Supabase with a search box.
- **Reset** → asks for confirmation, then clears Jarvis's *active* memory only. Your History tab and 7-day record are untouched by Reset.
- Press **Esc** any time to close the side panel, stop listening, or stop Jarvis mid-sentence.

If the auto-interrupt or auto-stop-after-pause feels too sensitive or not sensitive enough for your mic/room noise, open `frontend/index.html` and tweak these constants inside the `<script type="module">` block near the top:
```js
const VAD_THRESHOLD = 0.055;       // lower = more sensitive to your voice
const SILENCE_STOP_MS = 900;       // how long a pause before it auto-sends
const INTERRUPT_SUSTAIN_MS = 220;  // how long you must talk to trigger an interrupt
```

### Wake word ("Hey Rayyan")

While idle, the browser records a short ~1.7 second mic clip every 2.5 seconds and sends it to a small, fast Whisper model (`tiny`) on the backend just to check for the phrase — this is separate from the full-accuracy Whisper model used for your actual questions, so it stays cheap enough to poll continuously without bogging down your CPU. It only runs while idle; it stops the instant you're listening, thinking, or Jarvis is speaking, so it never competes with real recording.

This is **offline** like the rest of the voice pipeline — the wake-word clips never leave your machine.

To change the phrase or add more accepted variants (the tiny model sometimes mishears it), edit this list in `backend/main.py`:
```python
WAKE_WORD_VARIANTS = ["hey rayyan", "hey ryan", "hay rayyan", "hey rayan", "a rayyan", "hey raiyan"]
```
If it's triggering too often on background noise/conversation, or not triggering enough, you can also tune `WAKE_POLL_INTERVAL_MS` and `WAKE_CLIP_MS` inside `frontend/index.html`'s module script.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "backend unreachable" in the browser | Make sure `python main.py` is still running in PowerShell |
| Mic click does nothing | Check Windows Settings → Privacy → Microphone → allow desktop apps/browser access |
| `FileNotFoundError: Piper voice model not found` | You skipped Step 4 — download both `.onnx` and `.onnx.json` into `backend/voices/` |
| Response is slow | Normal on CPU. Try `WHISPER_MODEL_SIZE = "tiny"` in `main.py` for faster (slightly less accurate) transcription |
| Ollama connection refused | Open Ollama app so it's running in the tray, or run `ollama serve` manually |
| Garbled/no TTS audio | Double check both Piper files downloaded fully (the `.onnx` is ~60MB — if it's a few KB, the download failed) |
| `RuntimeError: SUPABASE_URL / SUPABASE_SERVICE_KEY not set` | You skipped Step 4b — create `backend/.env` from `.env.example` and fill in both values |
| History panel says "Could not load history" | Backend not running, or `.env` has the wrong URL/key — check the PowerShell window for a Supabase connection error on startup |
| Wake word never triggers | Say it a little slower/clearer — the `tiny` model used for wake polling is fast but not very accurate. Add more spellings to `WAKE_WORD_VARIANTS` in `backend/main.py` |
| Wake word triggers on its own / on background noise | Raise `WAKE_POLL_INTERVAL_MS` or add more specific variants; a TV or music in the background can occasionally get misheard as the phrase |
| 3D core doesn't render, rest of the app still works | Check the small red banner at the bottom of the screen — it names the actual error. Most likely a WebGL issue in your browser, not a script problem, since Three.js now loads from the local `frontend/vendor/three/` bundle rather than a CDN |
| Stats panels (CPU/RAM/disk/network) show "N/A" or odd numbers | Expected on some browsers — these are approximated from browser-only APIs (`performance.memory`, `navigator.storage`, `navigator.connection`), not real OS telemetry, and some of those APIs only exist in Chromium browsers |
| History/context isn't saving | Double-check you used the **service_role** key, not the **anon** key, in `.env` |

---

## Ideas to extend this later (all still free)

- **Wake word** ("Hey Jarvis") using the free `openWakeWord` library instead of click-to-talk
- **Streaming replies** so Jarvis starts speaking before Llama finishes generating
- **Function calling** — let Jarvis open apps, check weather (needs internet for weather), control Spotify, etc.
- Swap `llama3.2` for `llama3.2:1b` in `main.py` if you want faster replies on a lower-spec laptop

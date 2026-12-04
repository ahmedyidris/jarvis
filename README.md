# Jarvis — Your Personal Autonomous Chromebook Assistant

Jarvis is a lightweight, free-first AI assistant built for your Chromebook Linux container. Its main job is helping you stay organized and earn money safely—by remembering what you teach it, drafting safe local prep work (clip highlights, income checklists, outreach drafts), talking with you voice-first (with a fast text fallback), and locking every outward-facing action behind your manual approval.

---

## Quick Start: The 4 Essential Commands

Open your terminal inside `~/jarvis`:

### 1. Start Jarvis background services (clip watcher + scheduler)
```bash
cd ~/jarvis && ./start.sh
```

### 2. Talk to Jarvis (voice first, text fallback)
- **Conversation loop (type, hear reply via Kokoro TTS, type `stop` to quit):**
  ```bash
  cd ~/jarvis && ./talk.sh --loop
  ```
  *(Reads each line you type, answers through Groq + Second Brain memory, speaks aloud using Kokoro ONNX, falling back cleanly to Piper `amy` then plain text if audio isn't available. Type `stop` anytime to exit.)*
- **Push-to-talk (speak & listen):**
  ```bash
  cd ~/jarvis && ./talk.sh
  ```
  *(Press Enter to start/stop speaking. Uses ChromeOS mic via `arecord`, transcribes locally with `faster-whisper`, and speaks aloud with Kokoro ONNX -> Piper `amy` fallback.)*
- **Quick single question via text:**
  ```bash
  cd ~/jarvis && ./talk.sh --text "What are my top 3 ways to earn today?"
  ```
- **Check voice, Kokoro/Piper models & mic hardware:**
  ```bash
  cd ~/jarvis && ./talk.sh --probe
  ```

### 3. Check system health, RAM, approvals & recent actions
```bash
cd ~/jarvis && ./status.sh
```

### 4. Stop Jarvis (normal stop vs. emergency kill switch)
- **Stop background services normally:**
  ```bash
  cd ~/jarvis && ./stop.sh
  ```
- **Emergency Kill Switch (halts EVERYTHING immediately — core planner, voice, watcher, scheduler, daily autonomy):**
  ```bash
  touch ~/jarvis/STOP
  ```
  To let Jarvis run again later:
  ```bash
  rm ~/jarvis/STOP
  ```

---

## One-Time Setup: Add Your Free Groq API Key (Optional)

Jarvis runs safely offline out of the box using local rules and Second Brain search. To unlock cloud reasoning (`openai/gpt-oss-120b` / `llama-3.3-70b-versatile`):

1. Edit the private key file (never put keys inside `~/jarvis`):
   ```bash
   nano ~/.config/jarvis/.env
   ```
2. Replace the commented template line with your real Groq key:
   ```env
   GROQ_API_KEY=gsk_your_real_key_here
   ```
3. Save (`Ctrl+O`, `Enter`, `Ctrl+X`) and keep permissions locked down:
   ```bash
   chmod 700 ~/.config/jarvis
   chmod 600 ~/.config/jarvis/.env
   ```

---

## How Jarvis Works & Where Everything Lives

- **Core Settings**: [config.json](file:///home/ahmedyidris/jarvis/config.json) (models, voice, memory, safety RAM limits, schedule, clip size, paper watchlist)
- **Task Core & Safe Executor**: [jarvis/core.py](file:///home/ahmedyidris/jarvis/jarvis/core.py) (`python3 -m jarvis.core --goal "..."`, `--list-tools`, `--list-tasks`)
- **Second Brain Memory**: `~/jarvis/data/memory/` ([index.md](file:///home/ahmedyidris/jarvis/data/memory/index.md), `wiki/`, `raw/`, `log.md`, `memory.sqlite` FTS5 search)
- **Daily Income Autonomy**: [jarvis/autonomy.py](file:///home/ahmedyidris/jarvis/jarvis/autonomy.py) (`python3 -m jarvis.autonomy --run` proposes today's Top 3 income actions and saves local drafts in `~/jarvis/data/drafts/`)
- **Clips Pipeline**: Drop MP4s in `~/jarvis-clips/inbox/` -> vertical highlights appear in `~/jarvis-clips/drafts/*-highlight.mp4`
- **Paper Trading (Fake $10,000 Only)**: [jarvis/paper_trader.py](file:///home/ahmedyidris/jarvis/jarvis/paper_trader.py) (zero real brokers, zero real orders)
- **Logs & Daily Digests**: `~/jarvis/logs/` (`actions.jsonl`, `digest-YYYYMMDD.txt`, `watcher.log`, `scheduler.log`, `autonomy.log`)

---

## Manual Approval Safety Gate (Never Auto-Approves)

Jarvis **never** posts publicly, sends messages/emails, spends money, or logs into websites by itself. Instead, it writes a JSON request file inside `~/jarvis/approvals/pending/`.

- **Approve an action** (move it yourself):
  ```bash
  mv ~/jarvis/approvals/pending/<file>.json ~/jarvis/approvals/approved/
  ```
- **Reject an action** (delete it):
  ```bash
  rm ~/jarvis/approvals/pending/<file>.json
  ```

---

## Microphone & Voice Notes on Chromebook (Crostini)

1. In ChromeOS **Settings -> Developers -> Linux development environment**, make sure **"Allow Linux to access your microphone"** is turned **ON**.
2. Always use `./talk.sh` (or `/home/ahmedyidris/venv-ai/bin/python3`) so Jarvis finds `kokoro-onnx`, `soundfile`, `faster-whisper`, and the `piper` neural TTS binary (avoiding Debian's unrelated `/usr/bin/piper`), with Kokoro ONNX (`~/jarvis-x/models/kokoro/kokoro-v1.0.onnx`) as preferred voice and Piper `en_US-amy-medium` (`~/.local/share/piper-tts/voices/`) as fallback.
3. If neither Kokoro nor Piper is available (or in a headless terminal without speakers), `./talk.sh --loop` automatically falls back to plain text answers and never crashes. Type `stop` anytime to quit `--loop`.

---

## Memory Protection on 14 GB RAM

Jarvis caps its own process heap (`1536 MB`) and checks available RAM before launching heavy CPU work (`faster-whisper` transcription and `ffmpeg` video cuts). If free/available RAM drops below `900 MB`, Jarvis automatically pauses heavy jobs instead of crashing your Chromebook.

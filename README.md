# Jarvis — Your Personal Autonomous Chromebook Assistant

Jarvis is a lightweight, free-first AI assistant built for your Chromebook Linux container. Its main job is helping you stay organized and earn money safely—by remembering what you teach it, drafting safe local prep work (clip highlights, income checklists, outreach drafts), talking with you voice-first (with a fast text fallback), and locking every outward-facing action behind your manual approval.

---

## Quick Start: The 5 Essential Commands

Open your terminal inside `~/jarvis`:

### 1. Start Jarvis background services (clip watcher + scheduler)
```bash
cd ~/jarvis && ./start.sh
```

### 2. Talk to Jarvis (voice first, text fallback)
- **Hands-free microphone conversation loop (speak, pause/Enter, hear reply, say `stop` to quit):**
  ```bash
  cd ~/jarvis && ./talk.sh --voice
  ```
  *(Records from ChromeOS mic via `arecord` until silence or `[Enter]`, transcribes locally with `faster-whisper`, answers through Groq + Second Brain memory, and speaks aloud via **Kokoro -> egtts (Arabic) -> Piper -> plain text**. Say `stop` anytime to quit.)*
- **Text conversation loop (type, hear reply via Kokoro TTS, type `stop` to quit):**
  ```bash
  cd ~/jarvis && ./talk.sh --loop
  ```
  *(Reads each line you type, answers through Groq + Second Brain memory, speaks aloud, and repeats until you type `stop`.)*
- **Push-to-talk (single spoken turn):**
  ```bash
  cd ~/jarvis && ./talk.sh
  ```
  *(Press Enter to start/stop speaking a single question.)*
- **Quick single question via text:**
  ```bash
  cd ~/jarvis && ./talk.sh --text "What are my top 3 ways to earn today?"
  ```
- **Check voice, Kokoro/egtts/Piper models & mic hardware:**
  ```bash
  cd ~/jarvis && ./talk.sh --probe
  ```

### 3. Check system health, RAM, approvals & recent actions
```bash
cd ~/jarvis && ./status.sh
```

### 4. Autonomous Background Daemon & Morning Report
- **Queue a task for Jarvis to run on its own (`./jarvis-queue add / list / done`):**
  ```bash
  cd ~/jarvis && ./jarvis-queue add "Summarize today's clip drafts"
  cd ~/jarvis && ./jarvis-queue list
  cd ~/jarvis && ./jarvis-queue done <task_id>
  ```
- **Start / check / stop the single autonomous daemon (`jarvisd` -> `data/jarvisd.pid`, logs to `logs/daemon.log` & `logs/runner/YYYY-MM-DD.log`):**
  ```bash
  cd ~/jarvis && ./jarvis-daemon start
  cd ~/jarvis && ./jarvis-daemon status
  cd ~/jarvis && ./jarvis-daemon stop
  ```
  *(Prints the morning report once on startup. The runner may read files, write inside `~/jarvis`, and run read-only shell commands, with hard caps of 20 steps, 3 attempts, and 45 minutes per task. Anything that would post, send, spend, log in, install software, write outside `~/jarvis`, or touch `approvals/` is refused and written to `approvals/pending/`.)*
- **Read the morning report anytime:**
  ```bash
  cd ~/jarvis && ./jarvis-report
  ```
- **Track campaigns, clips, submissions & unpaid earnings (`./jarvis-money`, stored in `data/money.db`):**
  ```bash
  cd ~/jarvis && ./jarvis-money campaign add --platform whop --name "Clipping Campaign" --rate 1.5 --deadline 2026-12-06 --status open
  cd ~/jarvis && ./jarvis-money campaign list
  cd ~/jarvis && ./jarvis-money campaign show <campaign_id>
  cd ~/jarvis && ./jarvis-money clip add <campaign_id> ~/jarvis-clips/drafts/clip-highlight.mp4
  cd ~/jarvis && ./jarvis-money submit <clip_id> --link "https://..." --proof /path/to/proof.png
  cd ~/jarvis && ./jarvis-money status
  ```
- **Check overall project phase completion, tests, git, disk/RAM, `jarvisd`, and today's tasks:**
  ```bash
  cd ~/jarvis && ./jarvis-status
  ```

### 5. Stop Jarvis (normal stop vs. emergency kill switch)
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

- **Core Settings**: [config.json](file:///home/ahmedyidris/jarvis/config.json) (models, voice, memory, safety RAM limits, schedule, clip size, paper watchlist) and [config/voice-manifest.json](file:///home/ahmedyidris/jarvis/config/voice-manifest.json)
- **Skills Catalog & On-Demand Loader**: [jarvis/skills.py](file:///home/ahmedyidris/jarvis/jarvis/skills.py) + `~/jarvis/skills/` (`python3 -m jarvis.skills --list` lists all skills by name & description; `python3 -m jarvis.skills --load <skill-name>` prints a skill's `SKILL.md`)
- **Voice Routing & Arabic Optional Engine**: [jarvis/voice_router.py](file:///home/ahmedyidris/jarvis/jarvis/voice_router.py) (routes by language, accent, and gender with safe default fallback) and [jarvis/engines/egtts.py](file:///home/ahmedyidris/jarvis/jarvis/engines/egtts.py) (optional lazy-loaded Arabic TTS)
- **Autonomous Queue, Runner, Money & Reports**: [jarvis-queue](file:///home/ahmedyidris/jarvis/jarvis-queue) / [jarvis/queue.py](file:///home/ahmedyidris/jarvis/jarvis/queue.py) (`data/queue.json`), [jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py) (`logs/actions.jsonl` + `logs/runner/YYYY-MM-DD.log`), [jarvis-daemon](file:///home/ahmedyidris/jarvis/jarvis-daemon) (`data/jarvisd.pid`), [jarvis-money](file:///home/ahmedyidris/jarvis/jarvis-money) / [jarvis/money.py](file:///home/ahmedyidris/jarvis/jarvis/money.py) (`data/money.db`), [jarvis/report.py](file:///home/ahmedyidris/jarvis/jarvis/report.py) / [jarvis-report](file:///home/ahmedyidris/jarvis/jarvis-report), [jarvis-status](file:///home/ahmedyidris/jarvis/jarvis-status) / [jarvis/project_status.py](file:///home/ahmedyidris/jarvis/jarvis/project_status.py)
- **Inventory & Handover Docs**: [docs/INVENTORY.md](file:///home/ahmedyidris/jarvis/docs/INVENTORY.md), [docs/HANDOVER.md](file:///home/ahmedyidris/jarvis/docs/HANDOVER.md)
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
2. Always use `./talk.sh` (or `/home/ahmedyidris/venv-ai/bin/python3`) so Jarvis finds `kokoro-onnx`, `soundfile`, `faster-whisper`, and the `piper` neural TTS binary (avoiding Debian's unrelated `/usr/bin/piper`), with fallback chain **Kokoro -> `egtts` (Arabic only, if models are installed) -> Piper -> plain text**.
3. If optional `egtts` Arabic models, Kokoro, or Piper are unavailable (or in a headless terminal without speakers), `./talk.sh --loop` and `./talk.sh --voice` never crash and fall back cleanly to plain text answers. Type or say `stop` anytime to quit.

---

## Memory Protection on 14 GB RAM

Jarvis caps its own process heap (`1536 MB`) and checks available RAM before launching heavy CPU work (`faster-whisper` transcription and `ffmpeg` video cuts). If free/available RAM drops below `900 MB`, Jarvis automatically pauses heavy jobs instead of crashing your Chromebook.

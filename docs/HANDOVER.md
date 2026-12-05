# Jarvis Handover & Audit Brief

**Audit Date:** 2026-12-05 EET (`VERIFIED`)  
**Repository & Branch:** `/home/ahmedyidris/jarvis`, branch `autonomy-1206` at commit `0912003` (`VERIFIED`)  
**Target Hardware:** Chromebook ChromeOS Crostini container, Debian 13 (`x86_64`), Python `3.11.16` (`/home/ahmedyidris/venv-ai/bin/python3`), `ffmpeg 7.1.5`, `14 GB` RAM (`0` swap; `3.5 GB` available during audit), `72 GB` disk (`~24 GB` free) (`VERIFIED`).

> **Epistemic Labels Used Throughout:**
> - `VERIFIED`: Directly observed in files, logs, git state, or command/pytest output run on this repo.
> - `AGY REPORT`: Observed in prior build/probe runs during this session (not re-run after final edits).
> - `UNVERIFIED`: Future plans, unbuilt modules, external business prerequisites, or runtime paths not directly verified end-to-end here.

---

## 1. What the Project Is For

- Jarvis is a lightweight, free-first autonomous personal AI assistant built inside `~/jarvis` to help Ahmed stay organized, process short-form video clips, run daily local income-prep tasks autonomously, communicate voice-first (STT + TTS + text loops), and gate every risky/external side effect behind manual human approval (`VERIFIED` in [README.md](file:///home/ahmedyidris/jarvis/README.md) & [jarvis/](file:///home/ahmedyidris/jarvis/jarvis/)).
- Ultimate financial goal documented in plans is $500–$1,000/mo from clipping campaigns, bilingual AI training/micro-gigs, and B2B outreach drafts, **not** yet proven to generate live revenue (`UNVERIFIED` — depends on Whop Egypt payout compatibility and audience geo in [PROGRESS.md](file:///home/ahmedyidris/jarvis/PROGRESS.md)).

---

## 2. Hard Constraints (Never Violate)

1. **Zero spend / free only:** Python stdlib + already-installed packages in `~/venv-ai`, free Groq API tier, `ffmpeg`, local ONNX models. No paid APIs, no credit cards, no new web accounts (`VERIFIED` in [DECISIONS.md](file:///home/ahmedyidris/jarvis/DECISIONS.md)).
2. **Zero secrets in code, logs, or git:** `GROQ_API_KEY` lives strictly in env or `~/.config/jarvis/.env` (`chmod 600`). `.gitignore` excludes `.env*`, `approvals/`, `logs/`, `models/`, model binaries, `.mp3`/`.wav`, `*.pid`, `*.lock` (`VERIFIED` in [.gitignore](file:///home/ahmedyidris/jarvis/.gitignore) & [jarvis/safety.py](file:///home/ahmedyidris/jarvis/jarvis/safety.py)).
3. **Human-only approval gate:** [jarvis/approvals.py](file:///home/ahmedyidris/jarvis/jarvis/approvals.py) is sacred. Jarvis never posts publicly, sends messages, spends money, logs into sites, installs software, or moves files from `approvals/pending/` into `approvals/approved/` (`VERIFIED` in [jarvis/approvals.py](file:///home/ahmedyidris/jarvis/jarvis/approvals.py)).
4. **Emergency kill switch:** `touch ~/jarvis/STOP` halts `core.py`, `runner.py`, `voice.py`, `watch_clips.py`, `scheduler.py`, `autonomy.py`, and `jarvis-daemon` (`VERIFIED`).
5. **Chromebook resource caps & daemon discipline:** Keep under `~/jarvis`, never load >500 MB models recklessly on 14 GB / 0-swap RAM (`RLIMIT_DATA` cap 1536 MB, heavy job pause <900 MB available RAM in [jarvis/safety.py](file:///home/ahmedyidris/jarvis/jarvis/safety.py)), treat `~/jarvis-x` as read-only (note Kokoro `.onnx`/`.bin` still load from `~/jarvis-x/models/kokoro/`), and allow only one autonomous background runner (`jarvisd` via `./jarvis-daemon`) with no `systemd`/`supervisord`/extra workers (`VERIFIED`).

---

## 3. Re-Weighted Phase Status Table & Completion Today

Old legacy `jarvis-x` docs claimed `91%` completeness (`UNVERIFIED` — later audits proved 17/24 checks only tested file existence). Re-weighting strictly against today's working Jarvis mission:

| Phase / Track | Weight | Status | Earned % | Evidence & Verification Status |
|---|---:|---|---:|---|
| Phase 0–1: Audit & Config Scaffold | 5% | `done` | 5% | `VERIFIED`: [config.json](file:///home/ahmedyidris/jarvis/config.json), [jarvis/config.py](file:///home/ahmedyidris/jarvis/jarvis/config.py), [DECISIONS.md](file:///home/ahmedyidris/jarvis/DECISIONS.md) |
| Phase 2: Groq Brain & Offline Fallback | 10% | `done` | 8% | `VERIFIED`: [jarvis/brain.py](file:///home/ahmedyidris/jarvis/jarvis/brain.py) + live `groq:openai/gpt-oss-120b` calls in [logs/runner/2026-12-05.log](file:///home/ahmedyidris/jarvis/logs/runner/2026-12-05.log). Missing 2%: multi-provider failover (`litellm` -> Gemini/OpenRouter) when Groq hits 8k TPM limit. |
| Phase 3–4: 720x1280 Clipper & Watcher | 10% | `done` | 10% | `VERIFIED`: [jarvis/clipper.py](file:///home/ahmedyidris/jarvis/jarvis/clipper.py), [jarvis/watch_clips.py](file:///home/ahmedyidris/jarvis/jarvis/watch_clips.py), [start.sh](file:///home/ahmedyidris/jarvis/start.sh), tests pass |
| Phase 5 & D–E: Scheduler, Digest, Daily Prep & Health | 10% | `done` | 10% | `VERIFIED`: [jarvis/scheduler.py](file:///home/ahmedyidris/jarvis/jarvis/scheduler.py), [jarvis/digest.py](file:///home/ahmedyidris/jarvis/jarvis/digest.py), [jarvis/autonomy.py](file:///home/ahmedyidris/jarvis/jarvis/autonomy.py), [jarvis/health.py](file:///home/ahmedyidris/jarvis/jarvis/health.py), `./jarvis-status` |
| Phase 6: Approval Gate & Downstream Executors | 10% | `partial` | 5% | `VERIFIED` gate ([jarvis/approvals.py](file:///home/ahmedyidris/jarvis/jarvis/approvals.py)); `UNVERIFIED`/unbuilt post-approval upload/send executors (YouTube, TikTok, email) |
| Phase 7: Paper-Only Trader | 5% | `done` | 5% | `VERIFIED`: [jarvis/paper_trader.py](file:///home/ahmedyidris/jarvis/jarvis/paper_trader.py) (paper-only assertions + Yahoo chart JSON) |
| Phase A–B & Skills: Core Executor, Wiki+FTS5 & 17 Skills | 15% | `done` | 12% | `VERIFIED`: [jarvis/core.py](file:///home/ahmedyidris/jarvis/jarvis/core.py), [jarvis/memory.py](file:///home/ahmedyidris/jarvis/jarvis/memory.py), [jarvis/skills.py](file:///home/ahmedyidris/jarvis/jarvis/skills.py) (17 skills from `jarvis-x`). Missing 3%: `sqlite-vec` semantic search + auto skill loading in runner |
| Phase C: Voice Layer (Kokoro, Piper, `--loop`, `--voice`, Router, Lazy `egtts`) | 10% | `partial` | 7% | `VERIFIED` tests + `AGY REPORT` live Kokoro WAV (`99,644B`, `trim=False` workaround) + `MIC OK` (`arecord`/`aplay`) + STT `tiny` smoke; `UNVERIFIED` live end-to-end `--voice` conversation turn & `egtts` (`TTS` pkg missing; models at `/mnt/shared/MyFiles/egtts-v0.1` instead of `/mnt/chromeos/...`) + wake word/VAD |
| Autonomy Layer (`jarvis-queue`, `runner.py`, `jarvis-daemon`, `jarvis-report`) | 15% | `done` | 13% | `VERIFIED`: [jarvis/queue.py](file:///home/ahmedyidris/jarvis/jarvis/queue.py), [jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py), [jarvis-daemon](file:///home/ahmedyidris/jarvis/jarvis-daemon), [jarvis-report](file:///home/ahmedyidris/jarvis/jarvis-report), supervised run, `0912003` fixes, plus `build_context()` + `read_file` preflight grounding. Missing 2%: live post-fix supervised re-run + JSON repair |
| Money Tracker (`jarvis-money`, `data/money.db`, daily line in report/status) | 4% | `done` | 4% | `VERIFIED`: [jarvis/money.py](file:///home/ahmedyidris/jarvis/jarvis/money.py), [jarvis-money](file:///home/ahmedyidris/jarvis/jarvis-money) (`sqlite3` schema, campaign/clip/submit/status CLI + tests) |
| Clip Batching, Captions & Campaign Outreach | 6% | `not started` | 0% | `UNVERIFIED`: `auto-editor`, captions burn-in, campaign/inbox watchers, Telegram notifications not yet built |
| **TOTAL RE-WEIGHTED COMPLETION** | **100%** | — | **79%** | Computed identically by `./jarvis-status` (`VERIFIED`: 29/29 pytest pass) |

*(Note: Core platform, safety, autonomy, and money ledger scaffolding is largely complete; overall product completion toward an automated income-earning assistant is **79%** weighted.)*

---

## 4. What the Autonomy Layer Now Does & Supervised Run Findings

- **Components (`VERIFIED`):**
  - **Queue ([jarvis-queue](file:///home/ahmedyidris/jarvis/jarvis-queue), [jarvis/queue.py](file:///home/ahmedyidris/jarvis/jarvis/queue.py), [data/queue.json](file:///home/ahmedyidris/jarvis/data/queue.json)):** `add` / `list` / `done` / `next` / `complete` / `fail` backed by `fcntl.flock` and atomic temp-file + `fsync` + `os.replace` writes. Tasks carry `{id, text, goal, status, created_at, created, attempts, result}` and `next()` claims `"queued"` -> `"running"` once so concurrent workers never double-pick a task.
  - **Bounded Runner ([jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py)):** Claims next queued task, calls `GroqBrain` (offline safe fallback if offline), allows `read_file` and `write_file` strictly inside `~/jarvis` plus `shell=False` single-command read-only allowlist binaries, refuses anything that would post, send, spend, log in, install software, escape `~/jarvis`, or modify `approvals/*` (queuing a pending approval file in `approvals/pending/`), checks `~/jarvis/STOP` between every step, enforces **20 steps / 3 attempts / 45 min** per task, and logs every step to both [logs/actions.jsonl](file:///home/ahmedyidris/jarvis/logs/actions.jsonl) and `logs/runner/YYYY-MM-DD.log`.
  - **Daemon ([jarvis-daemon](file:///home/ahmedyidris/jarvis/jarvis-daemon)):** Single-instance `start` / `stop` / `status` using `nohup "$PYTHON_BIN" -m jarvis.runner`, pidfile `data/jarvisd.pid`, `/proc/$pid/cmdline` check, `logs/daemon.log`, and `STOP` check. Starts nothing else.
  - **Reports ([jarvis-report](file:///home/ahmedyidris/jarvis/jarvis-report), [jarvis-status](file:///home/ahmedyidris/jarvis/jarvis-status)):** Morning report prints ran, completed, failed (with error reason), pending approvals, and queued count; `./jarvis-status` prints phase completion, weighted %, test count, git branch/commit, disk/RAM, `jarvisd`, and today's tasks.
- **Real Supervised Run Evidence (`VERIFIED` in [data/queue.json](file:///home/ahmedyidris/jarvis/data/queue.json) & [logs/runner/2026-12-05.log](file:///home/ahmedyidris/jarvis/logs/runner/2026-12-05.log)):**
  - At `2026-12-05T12:50:13Z` and `12:52:06Z`, `./jarvis-daemon` + live `GroqBrain` (`openai/gpt-oss-120b`) executed two supervised batches of `"summarise today's logs"` and `"list the clips in drafts"`.
  - Both `"summarise today's logs"` tasks wrote output files ([summary.txt](file:///home/ahmedyidris/jarvis/summary.txt), [today_summary.txt](file:///home/ahmedyidris/jarvis/today_summary.txt)) — note their `read_file` steps missed the real log filenames (`logs/actions.jsonl` / `logs/runner/2026-12-05.log`), so the files contained placeholder summaries rather than log digests, yet demonstrated real Groq planning -> `write_file` -> task completion.
  - **Two Defects Exposed & Fixed (`VERIFIED` in commit `0912003`):**
    1. **Defect 1 (No tilde expansion):** Planner steps like `ls ~/jarvis/drafts` passed literal `~` under `shell=False` and failed (`No such file or directory`). **FIXED** in [jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py) (`_expand_user_prefix` expands leading `~`/`~/` and re-verifies strict containment inside `~/jarvis`, refusing escapes cleanly).
    2. **Defect 2 (False `"completed"` status on failed tasks):** Both `"list the clips in drafts"` tasks failed on their only step (`returncode: 2`) yet were recorded `status: "completed"`. **FIXED** in [jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py) & [jarvis/report.py](file:///home/ahmedyidris/jarvis/jarvis/report.py) (tasks with every step failing or no successful `read_file`/`write_file` now end as `"failed"`, store the last error reason in `result["reason"]`, and display under `Failed:` in `./jarvis-report`).
  - **Follow-Up Planner Hallucination Fix (`VERIFIED` via code & unit tests):** When `task_20261205T140944Z_595ff9` (`"list the clips in drafts"`) ran next, the planner invented non-existent `~/jarvis/data/drafts/README.txt` because it had no ground-truth listing of disk files. **FIXED** in [jarvis/runner.py](file:///home/ahmedyidris/jarvis/jarvis/runner.py): `build_context()` builds an expanded, name-only workspace listing capped at 60 lines (`CONTEXT`), `plan_task_steps()` instructs the planner to reference only listed paths (or inspect dirs with `shell` first), and `preflight_file_step()` skips missing `read_file` targets (`"path not in context / does not exist"`) — failing the task cleanly with `"planned paths do not exist"` if every step is skipped.
  - *(Note: A fresh supervised run on `~/jarvis` after these runner fixes has not yet been executed live: `UNVERIFIED` in production, `VERIFIED` by `test_runner_build_context_missing_read_preflight_and_existing_read` inside the `29 passed` pytest suite.)*

---

## 5. What Is Next in Order

1. **Confirm business blocker manually (`UNVERIFIED`):** Check whether Whop payouts work in Egypt (bank/wallet payout method) and whether your traffic reaches eligible geos (40%+ US/UK/CA/AU) before investing in automated YouTube/TikTok uploaders.
2. **Post-fix supervised re-run (`UNVERIFIED` live):** Queue `./jarvis-queue add "list the clips in drafts"` and `./jarvis-queue add "summarise today's logs"`, run `./jarvis-daemon start`, wait 1 min, and verify `./jarvis-report` + `./jarvis-status`. Also verify `./talk.sh --voice` live end-to-end with spoken speech.
3. **LLM resilience (`UNVERIFIED`, unbuilt):** Add `litellm` + `json-repair` (plus free Google Gemini key in `~/.config/jarvis/.env` and optional OpenRouter `:free`) in `jarvis/brain.py` so Groq's 8k TPM ceiling fails over cleanly; `tenacity==9.1.4` is already installed in `~/venv-ai`.
4. **Tier 1 / Storage hygiene (`VERIFIED` opportunity):** Copy `~/jarvis-x/models/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}` into `~/jarvis` if archiving `~/jarvis-x`; prune unused `faster-whisper-large-v3` (2.9 GB) & `~/.ollama` (15 GB) if free space tightens; freeze working packages into `requirements.txt`.
5. **Clip production & Outreach tier (`not started`):** Install `fonts-noto-core`, `auto-editor`, `opencv-python-headless`, `stable-ts` (`pillow` is already installed), wire caption burn-in (`jarvis/clipper.py`), inbox/campaign watchers feeding `data/money.db`, `sqlite-vec` semantic memory, and post-approval publishers/notification channel.

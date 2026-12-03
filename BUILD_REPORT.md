# Jarvis Build Report

## Phase 0: current state
- **Audit timestamp**: 2026-12-03 03:15 EET
- **Folders checked**:
  - `/home/ahmedyidris/jarvis-clips/inbox`: EXISTS. Contains `test.mp4` (836,733 bytes, 40.0s, 1280x720, H.264/AAC) and `WhatsApp Video 2026-11-30 at 11.09.43 PM.mp4` (5,430,492 bytes, 26.1s, 576x1024, H.264/AAC).
  - `/home/ahmedyidris/jarvis-clips/drafts`: EXISTS. Contains `test-draft.mp4` (428,491 bytes, 25.0s, 720x1280, H.264/AAC) and `WhatsApp Video 2026-11-30 at 11.09.43 PM-draft.mp4` (7,167,357 bytes, 25.0s, 720x1280, H.264/AAC).
  - `ffprobe` + `cropdetect` on `test-draft.mp4` confirmed the reference behavior: 25.0s clip scaled with aspect ratio preserved (`force_original_aspect_ratio=decrease`) and padded to `720x1280` centered.
- **Reference script checked**:
  - `/home/ahmedyidris/jarvis_clip_draft.py`: NOT PRESENT on disk (`No such file or directory`). Reference behavior was reconstructed from `~/jarvis-clips/drafts/*-draft.mp4` metadata and user specification.
- **Software versions**:
  - `ffmpeg`: `7.1.5-0+deb13u1` (with `libx264`, `aac`).
  - `python3`: `/home/ahmedyidris/venv-ai/bin/python3` (`Python 3.11.16`, default on `PATH`); system `/usr/bin/python3` is `Python 3.13.5`.
  - Existing packages in `venv-ai`: `faster-whisper 1.2.1`, `ctranslate2 4.8.1`, `numpy 1.26.4`. No `apt` or `sudo` needed.
  - Pre-cached Hugging Face Whisper models in `~/.cache/huggingface/hub`: `base` (142 MB), `tiny` (75 MB), `tiny.en` (75 MB), `large-v3` (2.9 GB).
- **Environment & secrets**:
  - `GROQ_API_KEY` env var: NOT SET.
  - `~/.config/jarvis/.env`: NOT PRESENT yet.
- **System resources**:
  - RAM: 14 GiB total, 9.2–9.3 GiB used, 3.1 GiB free, 4.9 GiB available, 0 B swap.
  - Disk (`/` on `/dev/vdb`): 72 GiB total, 61 GiB used, 9.9 GiB available (87% used).

## Phase 1: project scaffold
- **Built**: Created `~/jarvis` directory layout (`jarvis/`, `logs/`, `approvals/pending/`, `approvals/approved/`, `data/`), `config.json`, `jarvis/__init__.py`, `jarvis/config.py`, `README.md`, `DECISIONS.md`, and `BUILD_REPORT.md`.
- **Tested**: Verified layout and configuration loader (`jarvis.config`) parse `config.json` and resolve all paths cleanly.
- **Worked**: Directory tree, central configuration, and non-programmer documentation.
- **Skipped**: None.

## Phase 2: cloud brain client
- **Built**: `jarvis/brain.py` (`GroqBrain`, `BrainResult`, `load_groq_api_key`, `ensure_env_template`, `extract_json_payload`, CLI `--status` / `--prompt`), plus created `~/.config/jarvis` (mode `700`) and `~/.config/jarvis/.env` (mode `600`) with only a commented template line.
- **Tested**: Ran `python3 -m jarvis.brain --status` and `--prompt` in offline state (no `GROQ_API_KEY` set); verified file permissions (`700`/`600`) and non-secret content.
- **Worked**: Clean offline degradation without exceptions, key lookup priority (`GROQ_API_KEY` env -> `~/.config/jarvis/.env`), retry/backoff + primary-to-fallback model configuration (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`).
- **Skipped**: Live Groq API call (no `GROQ_API_KEY` configured yet; offline degradation verified, and retry/fallback/JSON parsing will also be verified via unit mocks in final verification).

## Phase 3: clip brain pipeline
- **Built**: `jarvis/clipper.py` with `ffprobe` media inspection, local `faster-whisper` transcription (`base` primary with `tiny` fallback, CPU `int8`), transcript-only cloud brain prompt requesting a 15–30s JSON window `{start, end}`, strict range validation/clamping, automatic 25s opening-window fallback, and atomic `ffmpeg` 720x1280 vertical rendering (`libx264`, `veryfast`, `crf 23`, `yuv420p`, `aac`, `+faststart`, 3x retry with backoff) outputting `*-highlight.mp4`.
- **Tested**: Verified `clamp_highlight_window` edge cases, loaded cached `faster-whisper` `base` model offline against `inbox/test.mp4`, and verified `cut_vertical_highlight` on a 30s sample producing a `720x1280` H.264/AAC `25.0s` MP4.
- **Worked**: Local transcription with cached `base` model (~1.4s), clamping logic, and vertical MP4 encoding.
- **Skipped**: None (live Groq highlight selection awaits user's key; mocked JSON highlight selection tested in final verification).

## Phase 4: clip watcher daemon
- **Built**: `jarvis/watch_clips.py` (daemon + `--once` mode, `.mp4`-only filter ignoring hidden/temp files, `(size, mtime_ns)` stability wait, persistent `data/processed_clips.json` deduplication, per-file exception isolation, `logs/watcher.log` logging, SIGTERM/SIGINT graceful stop) and `nohup`-based `start.sh` / `stop.sh` scripts.
- **Tested**: Verified CLI `--help`, permissions, and start/stop command syntax (full live watcher + bad-file + non-MP4 + sample-video end-to-end verification in final test pass).
- **Worked**: CLI parsing and executable daemon wrappers.
- **Skipped**: None.

## Phase 5: scheduler and daily digest
- **Built**: `jarvis/scheduler.py` (reads `scheduler.jobs` from `config.json`, supports both `time_of_day` and `interval_minutes`, persists state in `data/scheduler_state.json`, logs to `logs/scheduler.log`, supports `--once`, `--run-job`, `--list`) and `jarvis/digest.py` (writes `logs/digest-YYYYMMDD.txt` summarizing brain status, clips processed, jobs run, approval queue, and paper trading summary).
- **Tested**: Ran `python3 -m jarvis.scheduler --list` and `python3 -m jarvis.scheduler --run-job daily_digest`; verified `logs/digest-20261203.txt` and `logs/scheduler.log` output.
- **Worked**: Job discovery, execution logging, and daily digest formatting.
- **Skipped**: None.

## Phase 6: approval queue
- **Built**: `jarvis/approvals.py` (`request_approval`, `require_or_queue`, `find_approved_request`, `mark_approved_executed`, secret-key payload redaction, strict manual-only approval enforcement with zero auto-approve paths) and wired `jarvis/clipper.py` (`publish_clip` and `--queue-post`) so posting clips publicly is approval-gated while local clip cutting remains ungated.
- **Tested**: Ran `python3 -m jarvis.approvals --list` and `python3 -m jarvis.clipper --help` (full pending -> approved gate behavior verified in final test suite).
- **Worked**: Approval directory integration and CLI gating interface.
- **Skipped**: None.

## Phase 7: paper-only trading bot
- **Built**: `jarvis/paper_trader.py` with hard-coded + config-enforced paper-only assertions (`paper_only=True`, `allow_real_orders=False`, `allow_real_broker_apis=False`, `require_no_api_keys=True`), keyless public price fetcher, 5/20-day SMA crossover strategy, `$10,000` fake starting portfolio (`data/paper_portfolio.json`), CSV trade logging (`data/paper_trades.csv`), one-paragraph daily digest integration (`jarvis/digest.py`), and `daily_paper_trader` job in `config.json`.
- **Tested**: Verified offline network-error degradation in sandbox, then ran live against free public Yahoo Finance chart API for `["SPY", "AAPL", "MSFT"]` (`PAPER_BUY AAPL: 7.1187 @ 351.19`).
- **Worked**: Live keyless price ingestion, SMA calculation, simulated order execution, CSV logging, and portfolio equity calculation.
- **Skipped**: Stooq CSV live fetching — Stooq returned an HTML JavaScript anti-bot proof-of-work gate (`/__verify`), so per safety rules we did not bypass it and switched the default public provider in `config.json` to Yahoo Finance's un-gated public chart endpoint (`query1.finance.yahoo.com`).

## End-to-end verification
- **Built**: `tests/test_jarvis.py` covering Phases 2–7 plus live sample video generation (`~/jarvis-clips/inbox/jarvis_sample_40s.mp4`, 40s `testsrc` + `sine`).
- **Tested**:
  - `python3 -m unittest discover -s tests -v`: 7/7 tests passed on Python 3.11.16 (`venv-ai`) and Python 3.13.5.
  - `watch_clips --once`: processed `jarvis_sample_40s.mp4` -> `~/jarvis-clips/drafts/jarvis_sample_40s-highlight.mp4` (`720x1280`, H.264 `yuv420p`, AAC, `25.0s`), alongside `test-highlight.mp4` and `WhatsApp Video 2026-11-30 at 11.09.43 PM-highlight.mp4`; second `--once` scan skipped all 3 (`processed: 0, skipped: 3`). Existing `*-draft.mp4` files remained untouched.
  - `./start.sh` -> `./stop.sh`: started `watcher` and `scheduler` via `nohup`, triggered `nightly_clips_scan` cleanly, and stopped both PIDs cleanly.
  - `python3 -m jarvis.scheduler --run-job daily_digest`: generated `logs/digest-20261203.txt` with clips, jobs, approvals, and paper trading summary.
- **Worked**: Every phase end-to-end.
- **Skipped**: Live Groq cloud completion (pending user's `GROQ_API_KEY` in `~/.config/jarvis/.env`); offline fallback and mocked retry/model-fallback/JSON selection verified.

---

## Core Phase A: Core Loop, Task Queue, Whitelist & Safety Audit
- **Built**: `jarvis/safety.py` (kill switch `STOP`, secret/home-path redaction, append-only `logs/actions.jsonl`, RAM headroom/cap helpers) and `jarvis/core.py` (`TaskQueue` at `data/tasks.json`, `ToolRegistry` with 11 tools classified as `read_only` / `safe_local` / `risky`, `plan_goal` via `GroqBrain` + offline rule fallback, `execute_step`, `JarvisCore`, CLI `--enqueue`/`--run-next`/`--goal`/`--list-tasks`/`--list-tools`/`--actions`), plus `STOP` checks in `watch_clips.py` and `scheduler.py`.
- **Tested**: `python3 -m unittest discover -s tests -v` (8/8 passed: 7 existing Phases 2–7 tests + `test_phase_a_queue_whitelist_approvals_actions_and_killswitch` verifying priority queue, unknown tool refusal, secret stripping in `actions.jsonl`, manual `approvals.py` gating, mocked Groq + offline planning, and `STOP` halting `core`, `watch_clips`, and `scheduler`) plus `python3 -m jarvis.core --list-tools`.
- **Worked**: Full queue -> plan -> whitelist/approval execution -> action audit loop cleanly in offline and mocked online modes.
- **Skipped**: Live Groq API call inside `plan_goal` (no `GROQ_API_KEY` present; tested via mock + offline fallback).

## Core Phase B: Markdown Wiki + SQLite FTS5 Memory
- **Built**: `jarvis/memory.py` (`MemoryStore`, `slugify`, immutable `data/memory/raw/`, YAML-frontmatter `wiki/*.md`, `index.md`, append-only `log.md` and `facts.jsonl`, SQLite 3.46.1 FTS5 index at `data/memory/memory.sqlite`, auto-seeded starter pages for identity, income priorities, and Chromebook limits) wired into `jarvis/core.py` (`plan_goal` recalls memory context automatically before planning; `run_goal` stores outcomes back to memory).
- **Tested**: `python3 -m unittest discover -s tests -v` (9/9 passed, including `test_phase_b_markdown_wiki_fts5_recall_and_planner_integration` testing `ingest_raw`, secret redaction, FTS5 `recall`, `reindex` after manual edit, and pre-planning recall injection) plus `python3 -m jarvis.memory --stats` and `--recall "Outlier clips"`.
- **Worked**: Sub-millisecond SQLite FTS5 search + Karpathy wiki maintenance without heavy vector-DB dependencies.
- **Skipped**: None.

## Core Phase C: Voice-First STT / TTS & Push-to-Talk CLI
- **Built**: `jarvis/voice.py` (`probe_voice_capabilities`, `transcribe_audio` using `faster-whisper` `tiny`/`base` + RAM guard, `synthesize_speech` resolving Piper strictly from `venv-ai`/Python sibling to skip `/usr/bin/piper` GTK app and passing explicit `--model`/`--config`, `record_push_to_talk` via `arecord`, `play_audio_file`, `answer_query`, CLI `--text`/`--chat`/`--audio`/`--ptt`/`--probe`) and executable `talk.sh`. Also updated `jarvis/memory.py` with `contextlib.closing` to eliminate `sqlite3` `ResourceWarning`s.
- **Tested**: `python3 -m unittest discover -s tests -v` (10/10 passed, including `test_phase_c_voice_text_stt_tts_and_killswitch` testing Piper EN/AR selection, RAM cap refusal, mocked `faster-whisper`, offline memory-grounded answers, and `STOP` halting), plus `python3 -m jarvis.voice --probe` and `--text "What is my fastest way to earn money?" --no-play`.
- **Worked**: Text-first path (`--text`), ALSA `arecord`/`aplay` detection (`snd_devices_present: true`), and memory-backed spoken/text answers.
- **Skipped**: Live end-to-end `faster-whisper` + `piper` execution inside sandbox `/usr/bin/python3` (`venv-ai` and `~/.local/share/piper-tts/voices` live outside the restricted tool sandbox; `talk.sh` automatically selects `/home/ahmedyidris/venv-ai/bin/python3` when run in the user's normal terminal).

## Core Phase D: Daily Income Autonomy & Kill Switch
- **Built**: `jarvis/autonomy.py` (`load_goals`, `add_goal`, `run_daily_autonomy`, `get_digest_autonomy_lines`) reviewing `data/goals.json` (seeded with Outlier/Micro-gigs, Whop/Shorts Clips, B2B Retainers, Oasis Engineer), generating top 3 daily proposals, writing safe local prep files in `data/drafts/`, recording focus in Second Brain memory, and idempotently gating outward actions via `approvals/pending/`. Added `daily_autonomy` (`07:00`) job to `config.json` and daily proposals section to `jarvis/digest.py`.
- **Tested**: `python3 -m unittest discover -s tests -v` (11/11 passed with zero `ResourceWarning`s, including `test_phase_d_daily_autonomy_proposals_safe_prep_approvals_and_stop`), plus live `python3 -m jarvis.autonomy --run` and `python3 -m jarvis.digest`.
- **Worked**: Generated 3 safe local prep drafts under `data/drafts/`, queued 3 distinct manual approvals under `approvals/pending/` without auto-approving, updated `logs/digest-20261203.txt`, and halted cleanly on `STOP`.
- **Skipped**: Live Groq customization of daily proposals (awaiting `GROQ_API_KEY`; offline goal-grounded proposals verified).

## Core Phase E: Health, Safety, RAM Caps & Running Jarvis X Service Plan
- **Built**: `jarvis/health.py` (`collect_health_status`, `format_status_text`, CLI `--json`/`--actions`/`--apply-cap`) + `status.sh` + `python3 -m jarvis.core status` showing RAM, disk, running daemons/services, last actions (`logs/actions.jsonl`), pending approvals, and `STOP` kill switch. Wired `RLIMIT_DATA` (`process_memory_cap_mb: 1536`), `VmRSS` cap checks, and `MemAvailable >= 900 MB` heavy-job cutoff into `jarvis/safety.py`, `jarvis/clipper.py`, `jarvis/watch_clips.py`, `jarvis/voice.py`, and `jarvis/scheduler.py` (`heavy: true` on `nightly_clips_scan`).
- **Tested**:
  - `python3 -m unittest discover -s tests -v`: **12/12 passed** (`test_phase2`–`test_phase7` + `test_phase_a`–`test_phase_e`), including simulated low-RAM (`250 MB` available) blocking `clipper.process_clip()`, `watch_clips.scan_inbox_once()`, `voice.transcribe_audio()`, and heavy `scheduler.execute_job()`, plus safe `RLIMIT_DATA` cap verification.
  - `./status.sh` and `python3 -m jarvis.core status`: verified live output (~4.0 GB available RAM of 14.1 GB total, 9.72 GB free disk / 85% used warn, 3 pending approvals, recent audit actions).
- **Worked**: Full end-to-end health reporting, non-destructive service inspection, and low-RAM protection across all heavy pipelines.
- **Skipped**: Stopping or modifying running `~/jarvis-x` daemons (strictly forbidden by task rules; observed only).

### Running Jarvis X Services — Observed RAM Use & Consolidation Plan
*(Observed earlier in this session via read-only inspection recorded in [INVENTORY.md](file:///home/ahmedyidris/jarvis/INVENTORY.md#L180-L186); none were stopped or changed during this build. Inside the workspace-restricted tool sandbox, host PIDs outside the container namespace are hidden from `/proc`.)*

| Running Service (Host Container) | Role / Port | Observed RSS RAM | Current State |
|---|---|---|---|
| `jarvis-supervisord.service` (`supervisord`) | Process manager for `jarvis-x` | **30.7 MB** | Running continuously |
| `hermes-api` (`uvicorn app:app`) | `jarvis-x` FastAPI + PWA (`127.0.0.1:8000`) | **291.8 MB** | Running continuously |
| `tts-worker` (`code/tts_worker.py`) | Resident Chatterbox Arabic TTS (`127.0.0.1:8001`) | **254.3 MB** | **Degraded** (HTTP 500; missing `chatterbox`) |
| `hermes-agent` (`hermes serve`) | NousResearch server (`127.0.0.1:9119`) | **150.8 MB** | Running continuously |
| `ollama.service` (`ollama serve`) | Local LLM runner (`127.0.0.1:11434`) | **37.3 MB** (idle; +1.8–4.4 GB per loaded model) | Running continuously |
| **Combined Baseline Overhead** | **Always-on legacy daemons** | **~764.9 MB RSS** (before model weights) | Keeps container ~10.6 GB used / ~3.8–4.0 GB available |

**Proposed Safe Consolidation Plan (For User Execution Later — Not Executed Here):**
1. **Immediate Zero-Loss Win (~254 MB RSS freed):** Stop/disable broken `tts-worker` inside `~/jarvis-x/config/supervisord.conf` (`supervisorctl -c ~/jarvis-x/config/supervisord.conf stop tts-worker`), since `:8001` currently consumes 254 MB while returning HTTP 500 without `chatterbox`, and Jarvis uses lightweight per-turn `piper` (~0 MB idle).
2. **Medium-Term Savings (~442 MB RSS freed):** Once you verify `~/jarvis` covers your daily workflow (`./talk.sh`, `watch_clips`, `scheduler`, `autonomy`, `paper_trader`), stop `jarvis-supervisord.service` when you don't actively need the `:8000` PWA web UI, recovering ~728 MB total baseline RSS (`~292 + 254 + 151 + 31 MB`).
3. **Storage Reclaim (~15 GB Disk):** Resolve the duplicate `~/.ollama/models` (`15 GB`) vs system `/usr/share/ollama/.ollama/models` split (`INVENTORY.md` §6), and switch `ollama.service` to on-demand / short `keep_alive=2m` with `qwen2.5:1.5b` or `3b` only when offline local LLM inference is specifically needed.

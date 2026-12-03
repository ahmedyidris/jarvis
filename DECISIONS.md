# Jarvis Architecture & Build Decisions

1. **Python environment and zero-install strategy**:
   - **Decision**: Use `/home/ahmedyidris/venv-ai/bin/python3` (`Python 3.11.16`, already first on `PATH`) as the primary interpreter in startup scripts, while writing all Jarvis modules using Python standard library only (except `faster-whisper` for local transcription).
   - **Reason**: `venv-ai` already has `faster-whisper 1.2.1`, `ctranslate2 4.8.1`, and `numpy 1.26.4` installed, whereas `/usr/bin/python3` (`3.13.5`) is PEP 668 externally-managed and `pip install --user` cannot be used inside an active virtualenv. Using stdlib for HTTP (`urllib.request`), JSON, CSV, logging, and scheduling avoids extra `pip` dependencies and guarantees every non-transcription module works in any Python 3.11+ interpreter.

2. **Reference clip behavior reconstruction (Phase 0)**:
   - **Decision**: Preserve `scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1`, `libx264`, `-preset veryfast`, `-crf 23`, `-c:a aac`, `-movflags +faststart`, 25-second fallback window, and 3-attempt retry with backoff; add `-pix_fmt yuv420p` and atomic temporary output renaming.
   - **Reason**: `~/jarvis_clip_draft.py` did not exist on disk during Phase 0 audit, but `ffprobe` + `cropdetect` on existing `~/jarvis-clips/drafts/test-draft.mp4` and `WhatsApp Video 2026-11-30 at 11.09.43 PM-draft.mp4` confirmed `720x1280`, 25.0s, H.264 + AAC, and aspect-preserving decrease+pad centering. Adding `-pix_fmt yuv420p` prevents synthetic `yuv444p` inputs from producing drafts incompatible with mobile/web players while leaving existing `*-draft.mp4` files untouched.

3. **Whisper model choice (Phase 3)**:
   - **Decision**: Default to `faster-whisper` model `base` (`compute_type="int8"`, CPU), with automatic fallback to `tiny` if loading `base` fails or memory is constrained.
   - **Reason**: `models--Systran--faster-whisper-base` (142 MB) and `models--Systran--faster-whisper-tiny` (75 MB) are already cached in `~/.cache/huggingface/hub`. With ~4.9 GiB available RAM and ~9.9 GiB free disk, `base` fits safely without downloading anything new, and `tiny` provides an ultra-low-memory safety net.

4. **Non-destructive inbox handling and processed tracking (Phase 4)**:
   - **Decision**: Never delete or overwrite source files in `~/jarvis-clips/inbox` or existing `*-draft.mp4` files in `~/jarvis-clips/drafts`. Track processed clips in `data/processed_clips.json` using filename + file size + mtime nanoseconds.
   - **Reason**: Keeps original media intact, prevents reprocessing finished or permanently broken files on every poll loop, and automatically allows reprocessing only if a file is replaced with different content/size/mtime.

5. **Process management with nohup scripts (Phase 4)**:
   - **Decision**: Provide `start.sh` and `stop.sh` using `nohup` and PID files under `logs/`, verifying process command lines before stopping.
   - **Reason**: Works reliably in any Linux container without requiring `systemd --user` or root privileges.

6. **Manual-only approval workflow (Phase 6)**:
   - **Decision**: Any outward/risky action (`post_public`, `spend_money`, `send_message`, `use_login`) writes a descriptive JSON file into `approvals/pending/` and stops. Modules check `approvals/approved/` for matching files and never move files from `pending/` to `approved/` automatically.
   - **Reason**: Strictly enforces human-in-the-loop control before any external side effect.

7. **Paper-only trading design (Phase 7)**:
   - **Decision**: Fetch free, un-authenticated daily OHLCV JSON from Yahoo Finance public chart API (`https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=3mo&interval=1d`) for `["SPY", "AAPL", "MSFT"]`, run a simple 5/20-day SMA crossover strategy, and enforce hard-coded and config-level paper-only assertions (`paper_only=True`, `allow_real_orders=False`, `allow_real_broker_apis=False`, `require_no_api_keys=True`).
   - **Reason**: During live verification, Stooq CSV downloads returned a JavaScript anti-bot proof-of-work challenge page instead of CSV data. Per strict safety rules against bypassing anti-bot gates, Stooq was replaced with Yahoo Finance's un-gated public chart endpoint, which requires no account, no signup, and no API key. Hard assertions ensure the module refuses to run if real trading flags are ever modified.

8. **Shared safety layer, risk-classified tool whitelist & kill switch (Phase A)**:
   - **Decision**: Introduce `jarvis/safety.py` (kill switch `~/jarvis/STOP`, secret/path redaction, append-only `logs/actions.jsonl` with `origin`/`actor`, RAM headroom helpers) alongside `jarvis/core.py` (`TaskQueue` in `data/tasks.json`, `ToolRegistry` with `read_only` / `safe_local` / `risky`, `plan_goal` via `GroqBrain` with offline keyword fallback, and `execute_step` routing every `risky` tool through `jarvis/approvals.py`). Wire `STOP` checks into `watch_clips.py` and `scheduler.py`.
   - **Reason**: Reuses the proven `guard.js` (`STOP` + `actions.jsonl`) and `code/reply` (`planner`/`tool_router`/`Tool`) patterns from `~/jarvis-x` and `action_gate.rs` from `~/reference/mystic-oasis-core` using Python stdlib only, avoiding circular imports across existing modules while guaranteeing unwhitelisted tools are refused and risky actions never run unapproved.

9. **Karpathy Markdown Wiki + SQLite FTS5 memory store (Phase B)**:
   - **Decision**: Implement `jarvis/memory.py` (`MemoryStore`) under `data/memory/` using flat `wiki/*.md` YAML-frontmatter pages, immutable `raw/` snapshots, `index.md` catalog, append-only `log.md` and `facts.jsonl`, indexed by Python stdlib SQLite `FTS5` (`memory.sqlite`). Wire automatic recall before `plan_goal()` and outcome recording after `JarvisCore.run_goal()`.
   - **Reason**: Reuses the verified `~/my-second-brain/CLAUDE.md` wiki pattern and `~/jarvis-x/code/memory-bitemporal.js` freshness tracking without ChromaDB, `basic-memory`, or Ollama embedding RAM overhead on this 14 GB / 0-swap machine.

10. **Voice-first STT/TTS resolution and text-first fallback (Phase C)**:
   - **Decision**: Build `jarvis/voice.py` using `faster-whisper` (`tiny` default, `base` fallback, `int8` CPU, local cache first) and Piper ONNX TTS resolved strictly from `Path(sys.executable).parent / "piper"` or `~/venv-ai/bin/piper` (explicitly avoiding `/usr/bin/piper`, which is a Debian GTK mouse utility), plus explicit `--model`/`--config` flags pointing to `~/.local/share/piper-tts/voices/`. Support text mode (`--text`, `--chat`), WAV file turn (`--audio`), and push-to-talk (`--ptt`) with automatic playback fallback.
   - **Reason**: Reuses the real-machine fixes discovered in `~/jarvis-x/code/tts_engine.py` and `stt_engine.py` while keeping text interaction and offline voice tests working reliably whether or not live mic/Piper weights are mounted in the current session.

11. **Daily income autonomy loop & idempotent approval gating (Phase D)**:
   - **Decision**: Implement `jarvis/autonomy.py` reviewing `data/goals.json`, recalling `MemoryStore`, proposing 3 daily income actions (via `GroqBrain` or offline rule fallback), writing safe local markdown prep packets into `data/drafts/`, and queuing outward actions through `approvals.py` keyed per proposal ID/date so re-runs do not duplicate pending files. Add `daily_autonomy` (`07:00`) to `config.json` and include Top 3 income actions in `jarvis/digest.py`.
   - **Reason**: Produces actionable daily deliverables (Outlier/Micro-gig checklists, Whop/Shorts clip packs, B2B outreach drafts) automatically while guaranteeing zero external side effects without manual movement from `approvals/pending/` to `approvals/approved/`.

12. **Safe RAM capping (`RLIMIT_DATA` + RSS check + `MemAvailable` guard) without `RLIMIT_AS` thread traps (Phase E)**:
   - **Decision**: Cap Jarvis heap via `RLIMIT_DATA` (`process_memory_cap_mb = 1536`) alongside active self-RSS and `/proc/meminfo` `MemAvailable` checks (`heavy_job_min_available_ram_mb = 900`), instead of aggressive `RLIMIT_AS`, and refuse heavy jobs (`process_clip`, `transcribe_audio`, `nightly_clips_scan`) when free RAM is low.
   - **Reason**: `ffmpeg`, `ctranslate2`/`faster-whisper`, and OpenMP threads reserve large virtual address space (`VAS`) while keeping physical `VmRSS` small; capping `RLIMIT_DATA` + `VmRSS` + `MemAvailable` prevents OOM kills on a 0-swap Chromebook without crashing pthread/mmap initialization.

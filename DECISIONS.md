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

13. **Git checkpoint hygiene & `aider-build-1205` branch**:
   - **Decision**: Expand `.gitignore` to exclude `.env`, `.env.*`, `*.env`, `approvals/`, `logs/`, `models/`, `**/models/`, `*.onnx*`, `*.bin`, `*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`, `*.wav`, `*.mp3`, `*.ogg`, `*.flac`, `*.m4a`, `data/audio/`, `__pycache__/`, `*.pyc`, and `.pytest_cache/`. Untracked previously committed `logs/`, `data/audio/`, and `__pycache__/` paths from git index (`git rm --cached`) without deleting files on disk, committed checkpoint on `master`, and created branch `aider-build-1205`.
   - **Reason**: Keeps secrets, approvals, logs, model binaries, and personal audio out of git history while preserving every file on disk.

14. **Kokoro ONNX preferred TTS with strict Piper `amy` then plain-text fallback**:
   - **Decision**: Prefer Kokoro ONNX (`kokoro-onnx` + `soundfile`, cached lazily by path and class identity) using `~/jarvis-x/models/kokoro/kokoro-v1.0.onnx` and `~/jarvis-x/models/kokoro/voices-v1.0.bin` (`af_heart`, `en-us`), falling back strictly to Piper (`en_US-amy-medium`, or `ar_JO-kareem-medium` for Arabic) and then plain text (`engine="text_only"`), removing the intermediate `espeak-ng` hop. Pass `trim=False` to `Kokoro.create()` when accepted by its signature.
   - **Reason**: Live testing in `~/venv-ai` showed default `trim=True` imports `librosa.effects.trim -> sklearn -> pandas`, which fails with `ValueError: numpy.dtype size changed` under `numpy==2.4.6` / `pandas==1.5.3`. Passing `trim=False` runs clean ONNX synthesis (`~1.3s`) with zero package upgrades or breakage to shared `~/venv-ai` tools.

15. **Continuous `--loop` conversation mode in `talk.sh` and `jarvis/voice.py`**:
   - **Decision**: Add `run_voice_loop` in `jarvis/voice.py` (invoked by `./talk.sh --loop`) using existing `GroqBrain`, Second Brain recall, `synthesize_speech`, and `play_audio_file`. Resolve `input_fn`/`output_fn` inside the function (`input_fn or input`), ignore empty lines, re-check `~/jarvis/STOP` every turn, and exit cleanly on `stop` (case-insensitive) or EOF.
   - **Reason**: Reuses the verified voice/brain pipeline without launching heavy local LLMs or new background services, while keeping `builtins.input` cleanly mockable in `pytest`.

16. **Voice fallback & loop tests without host-weight coupling**:
   - **Decision**: Isolate `test_phase_c`'s Piper flag test block from the host 325 MB Kokoro file via temp `kokoro_model` path while keeping all 12 existing assertions intact, and add `test_voice_fallback_order_kokoro_piper_then_text` plus `test_voice_loop_reads_lines_answers_speaks_and_stops`.
   - **Reason**: Keeps unit tests fast, deterministic, and offline while proving Kokoro -> Piper `amy` -> plain-text fallback and `--loop` stop behavior.

17. **Git checkpoint & `port-jarvisx-1206` branch**:
   - **Decision**: Confirmed `.gitignore` excludes `.env`/`*.env`, `approvals/`, `logs/`, `models/`, `**/models/`, ONNX/checkpoint binaries, audio files (`*.wav`, `*.mp3`, `*.ogg`, etc.), and caches; created checkpoint commit `b6058b0` on branch `port-jarvisx-1206` before porting files from `~/jarvis-x`.
   - **Reason**: Guarantees clean rollback boundaries and keeps runtime audio (`huashu-design/assets/*.mp3`), templates, logs, and secrets out of git history.

18. **Skills port & stdlib YAML frontmatter loader (`jarvis/skills.py`)**:
   - **Decision**: Copied all 17 skill directories present in `~/jarvis-x/.agents/skills/` (every directory verified to contain a `SKILL.md`) read-only into `~/jarvis/skills/`, and built `jarvis/skills.py` using Python standard library only (`list_skills`, `get_skill`, `load_skill`, `parse_frontmatter`, plus `--list` / `--load` CLI).
   - **Reason**: Avoids adding external YAML dependencies (`PyYAML`) while loading only lightweight names/descriptions upfront and reading full `SKILL.md` instructions on demand.

19. **Voice manifest & Python router preserving defaults (`jarvis/voice_router.py`)**:
   - **Decision**: Copied `~/jarvis-x/code/voice-manifest.json` into `~/jarvis/config/voice-manifest.json` and ported both manifest lookup (`language`, `accent`, `gender`, honoring `primary: true`) and `voice-router.js` `ROUTES`/`UNSUPPORTED` tables into `jarvis/voice_router.py`, falling back cleanly to Jarvis's current default (`kokoro` `af_heart` for default/English, `piper` `ar_JO-kareem-medium` for Arabic) when unmatched, without changing default `synthesize_speech()` behavior.
   - **Reason**: Keeps existing voice defaults untouched while enabling accent/gender-aware routing across English and Arabic voices.

20. **Lazy Arabic-only `egtts` port without background daemon thread (`jarvis/engines/egtts.py`)**:
   - **Decision**: Ported `~/jarvis-x/code/egtts_engine.py` into `jarvis/engines/egtts.py`, keeping heavy `torch`/`torchaudio`/`TTS` imports strictly lazy inside `_load()` and returning cleanly (`None` from `synthesize()`, `{ok: False}` from `synthesize_wav()`) when models or dependencies are missing. Replaced the continuous `egtts-idle-unload` background daemon thread with lazy timestamp expiry checks (`_maybe_expire_idle`), and wired TTS fallback order strictly as Kokoro -> `egtts` (Arabic only) -> Piper -> plain text.
   - **Reason**: Respects the Chromebook no-new-daemon constraint and ~14 GB RAM limit while ensuring missing optional XTTS-v2 weights never break Arabic or English synthesis.

21. **Hands-free `--voice` microphone loop using pure-stdlib PCM silence & keypress detection (`jarvis/voice.py`, `talk.sh`)**:
   - **Decision**: Added `record_voice_turn()` (using `arecord -t raw -f S16_LE -r 16000 -c 1`, `array('h')` RMS energy calculation to stop after trailing silence or non-blocking `select` keypress, then writing WAV via stdlib `wave`) and extended `run_voice_loop(..., voice=True)` + `./talk.sh --voice` while keeping `--loop` unchanged and injecting mockable `record_fn`/`transcribe_fn`/`popen_fn`/`keypress_fn` parameters.
   - **Reason**: Works across Python 3.11 and 3.13 without deprecated `audioop` or external recording packages, tolerates headless non-TTY containers, and stops cleanly when speaking or typing `stop`.

22. **Autonomy checkpoint & `autonomy-1206` branch**:
   - **Decision**: Preserved the user's `config.json` change (`stt_model: "small"`), updated `test_phase_c`'s isolated test setup to pin `stt_model = "tiny"` without altering test assertions, added `*.pid` to `.gitignore`, and created checkpoint commit `f9f670a` on branch `autonomy-1206`.
   - **Reason**: Keeps the user's live Whisper preference intact while isolating unit tests and keeping runtime `data/jarvisd.pid` out of git.

23. **Atomic file-locked task queue (`jarvis/queue.py`, `data/queue.json`)**:
   - **Decision**: Implemented `jarvis/queue.py` (`add`, `list`, `next`, `complete`, `fail`, `increment_attempt`, plus CLI) backed by `data/queue.json`, using `fcntl.flock` on a sibling lockfile and atomic temp-file writes (`mkstemp` + `flush` + `os.fsync` + `os.replace`). Claiming via `next()` transitions `status` from `"queued"` to `"running"` inside the lock before returning.
   - **Reason**: Guarantees no two workers or calls can claim the same task twice and prevents partial JSON corruption on crash or disk errors.

24. **Strict runner sandbox, refusal-to-approval queue, STOP & hard caps (`jarvis/runner.py`)**:
   - **Decision**: Restricted runner actions to non-secret `read_file`, `write_file` strictly inside `~/jarvis` (excluding `approvals/`, `.git/`, `STOP`, and `.env*`), and `shell=False` single-command execution against a read-only allowlist (rejecting pipes, redirections, `pip`/`apt`/mutators, or `approvals` references). Refused steps call `request_approval()` in `jarvis/approvals.py` directly (never touching `approvals/approved/`), check `STOP` before every step, and enforce 20 steps/task, 3 attempts/task, and 45 minutes wall-clock/task with JSON-line logs in `logs/runner/YYYY-MM-DD.log`.
   - **Reason**: Gives Jarvis autonomous progress using `GroqBrain` (or safe local offline fallback) without letting Jarvis approve itself, install packages, post externally, or run indefinitely.

25. **Single-instance `jarvisd` daemon launcher (`./jarvis-daemon`) & isolated `JARVIS_CONFIG` env hook**:
   - **Decision**: Built executable `./jarvis-daemon {start|stop|status}` using `nohup "$PYTHON_BIN" -m jarvis.runner`, `data/jarvisd.pid`, `/proc/$pid/cmdline` verification (`jarvis.runner`), and `logs/daemon.log`, starting nothing else. Added optional `JARVIS_CONFIG` lookup in `jarvis/config.py`.
   - **Reason**: Prevents duplicate `jarvisd` instances or stale PID collisions without `systemd`, `supervisord`, or extra workers, while letting tests exercise real `nohup` start/status/stop cleanly in temp directories.

26. **Morning report & startup summary (`jarvis/report.py`, `./jarvis-report`)**:
   - **Decision**: Implemented `jarvis/report.py` and `./jarvis-report` summarizing queued, ran, completed, failed, and pending approval items from `data/queue.json`, `logs/runner/*.log`, and `approvals/pending/`. Wired `./jarvis-daemon start`, `./start.sh`, and `jarvis.runner` `run_loop` to print it once at startup.
   - **Reason**: Gives immediate visibility into what Jarvis did autonomously and what requires manual approval whenever Jarvis is started.

27. **CLI wrapper `./jarvis-queue`, dual task schema (`text`/`goal`, `created_at`/`created`), and action log mirroring**:
   - **Decision**: Added executable `./jarvis-queue` (`add`, `list`, `done`) alongside `python3 -m jarvis.queue`, stored both `text`/`created_at` and `goal`/`created` in `data/queue.json` tasks, and updated `log_runner_step` in `jarvis/runner.py` to also append every runner step to `logs/actions.jsonl` via `jarvis/safety.py:append_action()`.
   - **Reason**: Matches the exact CLI/schema expectations without breaking backward compatibility and unifies runner step observability inside Jarvis's main redacted action log.

28. **Runner path expansion (`~` / relative resolution) and honest failure statuses (`jarvis/runner.py`, `jarvis/report.py`)**:
   - **Decision**: Added `_expand_user_prefix` and strict containment verification in `validate_read_only_shell`, `read_file`, and `write_file` so leading `~`/`~/` expands (default `/home/ahmedyidris` / `$HOME`), relative paths resolve against `jarvis_home`, expanded tilde tokens are passed into `subprocess_run(shell=False)`, and any path resolving outside `~/jarvis` is refused and queued for approval. Marked a task `"failed"` (storing last step error reason in `result` and showing it under `Failed:` in `./jarvis-report`) whenever all steps fail or no `read_file`/`write_file` succeeded.
   - **Reason**: Prevents literal `~/jarvis/...` paths from failing under `shell=False`, closes tilde/relative read escapes outside `~/jarvis`, and avoids falsely reporting failed or no-op tasks as `"completed"`.

29. **Project status command (`./jarvis-status`) and epistemic docs (`docs/INVENTORY.md`, `docs/HANDOVER.md`)**:
   - **Decision**: Added `jarvis/project_status.py` and `./jarvis-status` computing phase readiness, weighted completion (`75%`), `pytest --collect-only` count, git branch/commit, disk/RAM headroom, `jarvisd` PID verification, and today's queue counts. Wrote `docs/INVENTORY.md` (all `>100 MB` home directories and old projects/backups/caches sorted by `du -sb`, read-only) and `docs/HANDOVER.md` with explicit `VERIFIED` / `AGY REPORT` / `UNVERIFIED` tags.
   - **Reason**: Gives a single fast health/progress command and an honest audit baseline without inflating completion percentages or deleting any user files.

30. **SQLite money ledger (`jarvis/money.py`, `./jarvis-money`) and daily line alerts**:
   - **Decision**: Implemented `jarvis/money.py` and `./jarvis-money` using Python stdlib `sqlite3` only (`data/money.db`, auto-created schema for `campaigns` and `clips`, ignored via `*.db*` in `.gitignore`), supporting `campaign {add|list|show}`, `clip add`, `submit`, `mark-paid`, and `status`. Integrated the single-line daily summary (due today, submitted unpaid, submission windows closing within 24h via `deadline` or `attached_at + submission_window_minutes`) into both `./jarvis-report` and `./jarvis-status`, updating weighted project completion to `79%`.
   - **Reason**: Tracks campaign caps, deadlines, submission windows, links, and unpaid earnings locally without adding dependencies or leaking payout data to git.

31. **Grounding runner planner in workspace `CONTEXT` listing + `read_file` preflight check (`jarvis/runner.py`)**:
   - **Decision**: Added `build_context()` expanding `~/` cleanly, listing file/dir names only for `~/jarvis`, `~/jarvis/data`, and `~/jarvis/drafts` (plus `data/` subdirs with `data/audio` ordered last so recordings do not crowd out drafts/queue files), capped at 60 lines with `[truncated]`. Injected this `CONTEXT` block into `plan_task_steps()` with explicit instructions to only use listed paths or list unlisted directories via `shell` first, and added `preflight_file_step()` skipping missing `read_file` paths (`"path not in context / does not exist"`) and failing tasks cleanly with `"planned paths do not exist"` when all steps are skipped (`write_file` continues allowing new files).
   - **Reason**: Without ground-truth workspace paths in its prompt, the LLM planner invented plausible but nonexistent files like `~/jarvis/data/drafts/README.txt` (`task_20261205T140944Z_595ff9`); grounding the prompt in real filenames plus preflight skip protection eliminates hallucinated reads while keeping token usage minimal on Groq's 8k TPM limit.

32. **Gemini first-class provider and `gemini -> groq -> local` brain fallback chain (`jarvis/providers/gemini.py`, `jarvis/brain.py`)**:
   - **Decision**: Added stdlib-only `jarvis/providers/gemini.py` (`GeminiProvider`, `GEMINI_MODEL = "gemini-2.5-flash"`, `fetch_gemini_models` / `confirm_model()` against `/v1beta/models`, typed `GeminiMissingKeyError` and `GeminiHTTPError`) loading `GEMINI_API_KEY` from env or `~/.config/jarvis/.env` (and added `GEMINI_API_KEY=` to `TEMPLATE_ENV_CONTENT`). Registered `PROVIDER_ORDER = ("gemini", "groq", "local")` in `jarvis/brain.py` so `GroqBrain.chat()` tries Gemini first and cleanly falls through to Groq (then offline `local`) on missing key, `429`, `5xx`, or transient errors without crashing the daemon.
   - **Reason**: Groq's free tier caps at 8k TPM and blocks transcripts, whereas a free Gemini API key provides 250k TPM with no credit card; putting Gemini first with `gemini-2.5-flash` (confirmed working free API tier per `/home/ahmedyidris/AGENTS.md`) removes the transcript bottleneck while keeping Groq and offline `local` mode as zero-downtime fallbacks.

33. **Switch Gemini default to `gemini-3.5-flash`, self-healing 404 model cache, `--live` smoke check, and runner listing/skipped-step resilience**:
   - **Decision**: Updated `GEMINI_MODEL = "gemini-3.5-flash"` in `jarvis/providers/gemini.py` and replaced trusted hardcoded selection with self-healing 404 resolution: on `404` from `:generateContent`, `GeminiProvider` fetches `/v1beta/models`, filters to `generateContent` IDs containing `flash`, drops suffixes `-image`, `-tts`, and `-preview`, ranks highest version number (excluding the 404'd ID), caches the resolved ID atomically in `~/.config/jarvis/model_cache.json`, logs which ID was resolved and why, and retries once (falling through to Groq if that retry fails). Added `./jarvis-status --live` (`jarvis/project_status.py`) for an explicit opt-in one-shot live check, added a strict folder-listing rule + sanitizer in `jarvis/runner.py` so listing/counting goals start with read-only `shell` listings rather than invented `read_file` calls, and updated `run_task()` to continue past skipped `read_file` steps and complete whenever any step succeeds (preserving `"planned paths do not exist"` when every step was skipped).
   - **Reason**: Live API testing showed `gemini-2.5-flash` returns `404` for new users while `gemini-3.5-flash` succeeds with higher token headroom than `-lite` and greater stability than `4.x` models; caching self-healed model resolutions prevents repeated 404s across runs, and runner listing/skip resilience prevents nonexistent guesses like `logs/operations.log` from aborting valid tasks.

34. **Deterministic filesystem listing handler, Gemini thought-part filtering, and brain latency telemetry**:
   - **Decision**: Added a deterministic folder-listing handler (`run_deterministic_listing`, `resolve_listing_folder`, `collect_workspace_dirs`) in `jarvis/runner.py` executing before `plan_task_steps()` is ever called; it walks `~/jarvis` up to depth 3 against the real filesystem, requires an unambiguous single match (failing clearly with real candidate names on 0 or >1 matches), asserts internally that only read-only `shell` steps are created (no `read_file` or `write_file`), and returns the shell output with `status="completed"`. Fixed `_extract_candidate_text` in `jarvis/providers/gemini.py` to skip thought-only / `thoughtSignature`-only parts and raise diagnosably with `finishReason` and `parts` count when no text remains, and added INFO-level per-call telemetry (`provider`, `model`, `latency_ms`, `approx_tokens_in/out/total`) in `jarvis/brain.py`.
   - **Reason**: Three separate live runs of `"list the clips in drafts"` (`task_20261205T140944Z_595ff9`, `task_20261205T150901Z_d6854c`, `task_20261205T153959Z_def1b6`) invented three nonexistent files (`README.txt`, `logs/operations.log`, `manifest.txt`) despite prompt rules; folder listing is fundamentally deterministic and gains zero value (plus 9+ second LLM latency) from model planning.

35. **Stage 2: Telegram outbound control bot, idempotent post-approval executors, and provider circuit breaker (`jarvis/telegram_bot.py`, `jarvis/executors.py`, `jarvis/approvals.py`, `jarvis/brain.py`)**:
   - **Decision**: Added `jarvis/telegram_bot.py` using stdlib `urllib.request` outbound HTTPS long-polling (`getUpdates` / `sendMessage`, zero open ports, strict `TELEGRAM_CHAT_ID` allowlist, bot token & URL redaction in all logs/errors, strictly typed `/status`, `/next`, `/approve <id>`, `/reject <id>`, `/report`, `/stop`, `/resume` commands with zero shell execution). Added `jarvis/executors.py` and wired `--approve` / `--reject` in `jarvis/approvals.py` plus `/approve` / `/reject` in Telegram: implemented `post_public` (atomic staging of posting kit JSON + `not_posted` tracking in `posts.json`, executed at most once idempotently) while leaving `spend_money`, `send_message`, and `use_login` unimplemented with explicit no-executor replies instead of faking execution; `require_or_queue` remains strictly manual-only. Added persistent per-provider health/circuit breaker and daily free-tier call caps in `data/provider_health.json` (`jarvis/brain.py`, `config.json`), degrading immediately across `PROVIDER_ORDER` on cooldown or cap exhaustion and surfacing daily counts and active cooldowns in `./jarvis-status`.
   - **Reason**: Enables remote phone control and visibility without inbound ports or auto-approval risks, guarantees approved actions never double-execute or claim fake completion when no safe connector exists, and prevents repeated 429/timeout stalls or quota exhaustion from blocking autonomous tasks.

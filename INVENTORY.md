# Jarvis Ecosystem Read-Only Inventory

**Audit Timestamp:** 2026-12-03 04:06 EET  
**Method:** Strictly read-only filesystem, git metadata, `.dist-info`, `ps`/`ss`/`systemctl`/`crontab`, and source/log reading. No code executed, no packages installed, no files modified or deleted, no secret values included.

---

## 1. Jarvis-Related Folders Under `~/` and Their Purpose

| Folder / File | Size | Purpose |
|---|---|---|
| `~/jarvis` | 536 KB | New lean Jarvis Cell Python workspace: Groq client, clip highlight pipeline + watcher, job scheduler, daily digest, manual approval gate, paper trader, `ARCHITECTURE.md`, `INVENTORY.md`. |
| `~/jarvis-clips` | 22 MB | Media staging folders (`inbox/` and `drafts/`) shared by the legacy 25s clip watcher (`*-draft.mp4`) and the new Jarvis highlight pipeline (`*-highlight.mp4`). |
| `~/jarvis-x` | 836 MB | Primary legacy Jarvis X monorepo (`master@99652aa`): FastAPI+React PWA (`app.py`, `web/`), `hermes.py`, Node autonomous agent (`code/`), Phase B video renderer, `sentinel/`, `quantum/`, `packages/model-gateway/`, `.agents/skills/`. |
| `~/.jarvis-x` | 216 KB | Runtime config & log dir for `jarvis-x` (`ollama-serve.log` plus `.env` secrets file, unread). |
| `~/.config/jarvis` | 4.0 KB | Secrets template directory (`700`) for `~/jarvis` containing mode-`600` `.env` template (commented placeholder only). |
| `~/my-second-brain` | 9.8 MB | Karpathy-style Markdown LLM Wiki (`raw/`, `wiki/`, `index.md`, `log.md`), Graphify AST graph (`graphify-out/`), `serve_memory.py`, and synced coding agent skills. |
| `~/reference` | 22 MB | Unmodified extracted reference zips: `mystic-oasis/` (2.2 MB zip), `mystic-oasis-core/` (1.1 MB zip), `my-second-brain/` (1.5 MB zip), `gta6-pipeline/` (1.5 MB zip). |
| `~/venv-ai` | 3.7 GB | Shared Python 3.11.16 virtualenv (`266` packages) powering `jarvis-x`, `hermes serve`, `tts_worker.py`, `faster-whisper`, `kokoro`, `piper-tts`, `torch`, `chromadb`, `fastapi`. |
| `~/JarvisWorkspace` | 0 B | Empty placeholder workspace directory. |
| `~/hermes-agent` | 1.2 GB | Cloned NousResearch `hermes-agent` (`v0.21.3`, `main`) providing the `hermes` CLI/server (`hermes serve`), 58 bundled skills, 150 optional skills, and multi-platform gateway/tools. |
| `~/.hermes` | 4.4 MB | Active runtime home for `hermes-agent` & `hermes.py`: `state.db`, `shared-state.db`, `SOUL.md`, `audio/`, `audio_cache/`, `cron/`, `memories/`, `skills/` (58 synced skills). |
| `~/starnet` | 7.2 GB | Separate multi-agent pixel-art station harness (`androoAGI/starnet`, `feat/harness-backend`) with Node sidecar (`:8787`), vanilla JS canvas frontend, and `node_modules`. |
| `~/llmfit` | 60 MB | Cloned `AlexsJones/llmfit` Rust CLI/TUI tool for sizing local LLMs to CPU/RAM/GPU hardware. |
| `~/.ollama` | 15 GB | User-level Ollama model store (`6` models) and SSH keypair (`id_ed25519`); note `ollama.service` actually reads `/usr/share/ollama/.ollama/models`. |
| `/usr/share/ollama` | *(unreadable)* | System-level Ollama store used by `ollama.service` (`Permission denied` to non-root user). |
| `~/.cache/huggingface` | 3.2 GB | Cached CTranslate2 `faster-whisper` models (`large-v3`, `base`, `tiny`, `tiny.en`). |
| `~/.local/share/piper-tts` | 242 MB | Downloaded Piper `.onnx` neural TTS voice packs (4 voices, EN + AR). |
| `~/.local/share/pipx` | 669 MB | Isolated `pipx` virtualenv for `aider-chat`. |
| `~/.local/share/uv` | 236 MB | `uv`-managed Python toolchains (`cpython-3.11.16`, `cpython-3.14.0`) and `ruff`. |
| `~/.claude` | 1.9 GB | Claude Code settings, cache (`sql.js`), plugins, and `~/.claude/skills/` (`gstack` suite + `setup-gbrain` + `sync-gbrain`). |
| `~/.gstack` | 20 KB | GStack runtime/brain detection state cache (`.gbrain-local-status-cache.json`, `gbrain-detection.json`). |
| `~/.composio` | 340 MB | Composio CLI/connector installation for SaaS app integrations. |
| `~/.gemini` | 124 MB | Gemini / Antigravity CLI runtime state, builtin skills, conversations, and project configs. |
| `/mnt/shared/MyFiles/voicetut-tts` | 2.4 GB | External TTS checkpoint/tokenizer files (`model.safetensors`, `reference_speakers`) in ChromeOS shared storage. |
| `~/fix-jarvis.sh` | 8.0 KB | Maintenance script patching `tts_worker.py`, removing fake `chatterbox` stub, restarting `supervisord`, and running `jarvis-x` health checks. |
| `~/install-hermes.sh` | 172 KB | Upstream NousResearch installer script (`hermes-agent`). |

---

## 2. Skills, Tools, Modules, Scripts & Agent Definitions

### 2.1 `~/jarvis` (Current Lean Jarvis Cell)
- `~/jarvis/jarvis/__init__.py` — Package marker (`0.1.0`).
- `~/jarvis/jarvis/config.py` — Loads `config.json`, resolves paths, initializes runtime directories and rotating file/stream loggers.
- `~/jarvis/jarvis/brain.py` — Groq OpenAI-compatible client (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`) with 3x backoff, `.env` (`600`) lookup, and offline fallback.
- `~/jarvis/jarvis/clipper.py` — `ffprobe` + local `faster-whisper` (`base`/`tiny`) transcription, transcript-only highlight selection + clamping, atomic `ffmpeg` `720x1280` cut, and gated `publish_clip`.
- `~/jarvis/jarvis/watch_clips.py` — Polls `~/jarvis-clips/inbox` for stable MP4s, isolates bad files, prevents reprocessing via `data/processed_clips.json`, supports `--once`.
- `~/jarvis/jarvis/scheduler.py` — Config-driven `time_of_day` / `interval_minutes` runner with persistent `data/scheduler_state.json`, `--once`, and `--run-job`.
- `~/jarvis/jarvis/digest.py` — Generates `logs/digest-YYYYMMDD.txt` summarizing brain status, clips, jobs, approvals, and paper trading.
- `~/jarvis/jarvis/approvals.py` — Human-in-the-loop gate writing `post_public`/`spend_money`/`send_message`/`use_login` requests to `approvals/pending/` (zero auto-approve).
- `~/jarvis/jarvis/paper_trader.py` — Hard-limited paper-only 5/20-day SMA crossover bot (`SPY`, `AAPL`, `MSFT`) using keyless Yahoo Finance chart JSON.
- `~/jarvis/start.sh` / `~/jarvis/stop.sh` — `nohup`-based background launcher and PID-verified graceful stopper for `watch_clips` and `scheduler`.
- `~/jarvis/tests/test_jarvis.py` — Unit/integration suite (7 tests) covering Phases 2–7.

### 2.2 `~/jarvis-x` (Legacy Jarvis X Monorepo + Live Local Extensions)
- **Web API, Core Brain & Security:**
  - `~/jarvis-x/app.py` — FastAPI server (`:8000`) serving React PWA, `/api/ask`, `/api/voices`, `/api/killswitch`, and `/v1/chat/completions` + `/v1/models`.
  - `~/jarvis-x/hermes.py` — `HermesCore` SQLite conversation store (`~/.hermes/state.db`), tier routing, dynamic `_module_index()`, and market context injection.
  - `~/jarvis-x/bin/jj` — CLI entry (`ask`, `plan`, `status`) for querying and checking `jarvis-x`.
- **Voice, STT, TTS & Vision:**
  - `~/jarvis-x/code/stt_engine.py` — CPU `faster-whisper` wrapper defaulting to `large-v3` (`JX_STT_MODEL`).
  - `~/jarvis-x/code/tts_engine.py` — Unified TTS router dispatching to Piper (`~/.local/share/piper-tts/voices/`), Kokoro, MMS-TTS, or EGTTS.
  - `~/jarvis-x/code/tts_worker.py` — Resident FastAPI server (`:8001`) intended for 5 GB `chatterbox-eg` (currently running degraded).
  - `~/jarvis-x/code/egtts_engine.py` — Lazy-loading Coqui XTTS-v2 Egyptian Arabic voice-cloning engine with idle auto-unload.
  - `~/jarvis-x/code/arabic_text.py` — Arabic script normalization helper for Chatterbox-Egyptian TTS.
  - `~/jarvis-x/code/kokoro.js` — Node wrapper invoking Kokoro-82M US/UK offline English TTS.
  - `~/jarvis-x/code/voice.js`, `voice-router.js`, `voice-layer-manager.js` — Audio recording (`arecord`) and accent-based TTS engine routing in Node.
  - `~/jarvis-x/code/accessible-stt.js`, `accessible-tts.js`, `accessibility-integration.js`, `accessibility-utils.js`, `caption-layer.js`, `keyboard-nav.js`, `i18n-config.js`, `wcag-audit.js`, `screen-reader-test.js`, `full-accessibility-init.js` — EN/AR i18n, live TTS captions, keyboard navigation, and WCAG 2.1 AA audit helpers.
  - `~/jarvis-x/code/drive-voice-sync.py`, `code/sync-voice-drive.sh`, `code/segment-recording.py` — Google Drive voice sync and 5–10s Tortoise audio segmentation.
  - `~/jarvis-x/code/vision.js` — Direct Ollama `moondream` image analysis client.
- **JS Autonomous Agent, Routing & Safety:**
  - `~/jarvis-x/code/agent.js`, `agent-with-data.js`, `agent-data-integration.js`, `planner.js`, `query.js`, `jarvis-x.js` — Interactive JSON-action agent loop, planner, and minimal REPL.
  - `~/jarvis-x/code/scheduler.js`, `supervisor.js`, `watcher.js` — Unattended read-only timer loop (`schedules.json`), AVO stagnation detector (`logs/scheduled.jsonl`), and URL page-diff monitor (`watchers.json`).
  - `~/jarvis-x/code/guard.js`, `validate.js`, `lib.js`, `exec.js`, `shell.js`, `stop.js`, `status.js`, `selfdebug.js` — `.jarvis-x-STOP` kill switch, append-only `logs/actions.jsonl` (`origin`/`actor`), schema + `OFF_LIMITS` validator, symlink-safe jail, allowlisted `spawnSync`, and read-only audit analyzer.
  - `~/jarvis-x/code/router.js`, `router.py`, `universal-router.js`, `gemini.js`, `local.js` — JS tier classifier/router, Python tier->(model, voice) mapper, Gemini API caller, and Ollama `qwen2.5:3b` client.
  - `~/jarvis-x/code/eval-agent.js`, `eval-cases.js`, `jest-runner.js`, `sweep.js`, `weekly-sweep.js` — Agent routing eval harness, custom test runner, and zero-assertion/doc-drift CI sweeps.
- **Data Providers & Unwired `packages/model-gateway`:**
  - `~/jarvis-x/code/data-layer.js`, `data-layer-integration.js`, `cache-layer.js`, `audit-trail.js` — Cached data-source abstraction layer.
  - `~/jarvis-x/code/providers/` (`registry.js`, `cli.js`, `base-provider.js`, `market-brief-provider.js`, `crypto-provider.js`, `energy-provider.js`, `news-provider.js`, `stooq-provider.js`, `tradingview-provider.js`, `coqui-provider.js`, `piper-provider.js`, `tortoise-provider.js`) — Universal model registry + CLI bridge and market/TTS provider adapters.
  - `~/jarvis-x/packages/model-gateway/src/` (`gateway.js`, `breaker.js`, `budget.js`, `tier-policy.js`, `store.js`, `telemetry.js`, `report.js`) — Tested standalone multi-provider circuit-breaker & budget package (deliberately unwired).
- **Bitemporal Memory & Trading:**
  - `~/jarvis-x/code/memory.js`, `memory-bitemporal.js`, `memory-embed.js`, `memory-policy.js`, `memory-repair.js`, `memory-sweep.js`, `memory-inbox.js` — Flat `observed.jsonl` store plus unwired 7-layer append-only bitemporal fact store (`nomic-embed-text` similarity + staleness decay).
  - `~/jarvis-x/code/paper-trading.js`, `market-collect.js`, `market-analyst.js`, `trade-advisor.js`, `market-brief.js`, `trading-performance.js` — Advisory-only `PaperBook`, historical price collector, range signals, and performance metrics.
- **Reply Tool-Calling Loop & Jarvis Engineer (`~/jarvis-x` local Python additions):**
  - `~/jarvis-x/code/reply/` (`engine.py`, `planner.py`, `resolver.py`, `tool_router.py`, `digest.py`, `tools/base.py`, `tools/system_stats.py`, `tools/weather.py`) — Multi-step local planner + tool execution loop calling `:8002` backend for `SystemStatsTool` and `WeatherTool`.
  - `~/jarvis-x/code/engineer/` (`core/scan.py`, `core/state.py`, `evidence/storage.py`, `evidence/file_intel.py`, `diagnose.py`, `diagnose_file_intel.py`, `explain.py`) — Read-only storage & cache clutter scanner with deterministic diagnosis rules and Ollama plain-language explanations.
- **Media Pipelines & Dashboard:**
  - `~/jarvis-x/code/verticals/clipper/` (`__init__.py`, `ingest.py`, `transcribe.py`, `score.py`, `render.py`) — Local 9:16 highlight clipper outputting unapproved `media/clips/manifest.json`.
  - `~/jarvis-x/code/content-{cli,draft,fidelity,pipeline,render,distribute}.js`, `process-content.js` — Gated content workflow CLI and numeric fidelity checks.
  - `~/jarvis-x/automation/phase-b/` (`content_generator.py`, `economic_facts_generator.py`, `commodities_macro_generator.py`, `geopolitical_risk_generator.py`, `video_renderer.py`, `higgsfield_integration.py`) — 4-vertical MoviePy vertical video generators.
  - `~/jarvis-x/dashboard/` (`dashboard.html`, `mic-diagnostic.html`, `jarvis_data.js`, `poll_system_stats.py`, `serve.sh`, `speak.sh`) — Standalone legacy stats/mic dashboard (`:8002`).
  - `~/jarvis-x/scripts/` (`arabic_bakeoff.sh`, `ask_jarvis.sh`, `backup.sh`, `gen-fidelity-fixture.py`, `live-data.js`, `reclaim-space.sh`, `restore.sh`, `score.sh`, `start-jarvis.sh`, `status.sh`, `sync.sh`, `talk.sh`, `verify/*`) — Ops, backup, voice loop, status check, and verification scripts.
- **Isolated Side Projects Inside `~/jarvis-x`:**
  - `~/jarvis-x/sentinel/` (`app/main.py`, `app/graph.py`, `app/state.py`, `agents/{triage,retriever,hypothesis,critic,report_writer,llm,util}.py`, `store/{embeddings,vector_store}.py`, `eval/eval_harness.py`, `scripts/{setup.sh,seed_store.py}`) — LangGraph 5-agent incident-response copilot (`:8420`, separate from Jarvis).
  - `~/jarvis-x/quantum/` (`circuits.py`, `features.py`, `baseline.py`, `benchmark.py`) — PennyLane variational quantum intent-classifier benchmark (unwired research).
- **Agent Skills & Commands Inside `~/jarvis-x`:**
  - `~/jarvis-x/.claude/commands/merge-blueprint.md` — Interactive reconciliation workflow for merging blueprint plans.
  - `~/jarvis-x/.agents/skills/` (17 skills, mirrored in `.claude/skills/`): `brandkit`, `design-taste-frontend`, `design-taste-frontend-v1`, `full-output-enforcement`, `gpt-taste`, `high-end-visual-design`, `huashu-design`, `icm-architect`, `image-to-code`, `imagegen-frontend-mobile`, `imagegen-frontend-web`, `impeccable`, `industrial-brutalist-ui`, `midwit`, `minimalist-ui`, `redesign-existing-projects`, `stitch-design-taste` (UI/design & prompt-engineering skills).

### 2.3 `~/my-second-brain`
- `~/my-second-brain/CLAUDE.md`, `AGENTS.md` — LLM Wiki schema, guardrails, and Graphify query protocol.
- `~/my-second-brain/serve_memory.py` — Minimal FastAPI server (`:8081`) shelling out to `basic-memory search --project second-brain`.
- `~/my-second-brain/agent/skills/` (mirrored in `.agents/skills/` and `.claude/skills/`): `agent-browser` (headless browsing), `arabic-design` (RTL/Arabic UI design), `caveman` (ultra-terse token-saving output mode), `find-skills` (skill discovery), `karpathy-guidelines` (surgical LLM coding discipline), `ui-ux-pro-max` (UI/UX design system generator + scripts/data).
- `~/my-second-brain/.claude/skills/agent-starter-kit/` — Installer script/skill bundling starter skills and plugins.
- `~/my-second-brain/.claude/skills/graphify/` (mirrored in `.codex/skills/graphify/`) — Graphify codebase/knowledge graph query skill (`graphify-out/GRAPH_REPORT.md`).

### 2.4 `~/reference/` (Unmodified Reference Extracts)
- `~/reference/mystic-oasis/mystic-oasis-master/` — Earlier snapshot of `~/jarvis-x` (adds `PROJECT_SCOPE.md`, `automation/phase-b/script_renderer.py`, `code/test-content-render.js`; lacks `code/engineer/`, `code/reply/`, `.agents/skills/`).
- `~/reference/mystic-oasis-core/mystic-oasis-core-main/`:
  - Rust crates: `crates/oasis-core/src/{lib,rules,action_gate,vault,compute_router,network_gate,p2p_mesh,p2p_mdns,storage,file_intel,merge_engine,security_check,profiler,telemetry_gate,support_report}.rs` (redaction, `F-001`..`F-013`, AES-GCM/Argon2 Chest, sovereign gates, BLE/mDNS stubs), `crates/oasis-exposure` (`/proc/net/tcp` port scan), `crates/oasis-brand` (TOML embedding + leak tests), `crates/oasis-cli`, `crates/oasis-report`.
  - Rust binaries & Tauri apps: `apps/oasis-engineer`, `apps/oasis-operator`, `jarvis-app/`, `edfu-app/`.
  - Python & Node tools: `jarvis_agent.py`, `super_agent.py`, `genesis_agent.py`, `genesis_rag.py`, `overnight_research.py`, `ask_my_files.py`, `code_agent.py`, `watch_code_agent.py`, `python/ai_bridge/{bridge,validator}.py`, `voice/{stt_engine,tts_engine}.py`, `scripts/{prove.sh,ports_check.sh,server.py,e2e.py,leak_test.py,offline_test.py}`, `infrastructure/local-llm-mcp/` (17-tool MCP server over `llama-server`/Ollama), `infrastructure/llm-pentest/`.
- `~/reference/my-second-brain/my-second-brain-master/` — Archive snapshot matching `~/my-second-brain` (except `.claude/skills/` links are file symlinks vs expanded dirs).
- `~/reference/gta6-pipeline/gta6-pipeline-main/`:
  - `scrape_trends.py` (Reddit `r/GTA6` RSS -> `trends_vault.db`), `auto_studio.py` (Ollama storyboard + Kokoro-82M + `faster-whisper` `.ass` karaoke + FFmpeg 62s/28s masters), `daemon.py` (`02_raw_cloud_renders/` watcher), `prep_publishing.py` (A/B viral packaging + tracker CSV), `compile_weekly.py` (8m+ YouTube compilations + chapters), `dashboard.py` (CLI console), `web_hub.py` (`:8888` prompt/upload/preview server), `export_prompts_html.py`, `generate_batch_episodes.py`, `setup_mesh.sh`, `gta6_wan21_comfyui_kaggle.ipynb`.

### 2.5 `~/hermes-agent`, `~/.hermes`, `~/.claude/skills`, `~/starnet`, `~/llmfit` & Home Scripts
- `~/hermes-agent` (`hermes-agent==0.21.3` installed in `venv-ai`):
  - Core runtime & server: `cli.py`, `run_agent.py`, `batch_runner.py`, `mcp_serve.py`, `acp_adapter/`, `gateway/`, `cron/`, `hermes_state*.py` (SQLite FTS5 + WAL sessions), `agent/` (~160 modules covering Anthropic/Gemini/Codex/OpenAI adapters, context compression, credential pools, moa loops, redaction).
  - Tool modules (`tools/`, ~160 files): `terminal_tool*.py`, `file_operations*.py`, `browser_tool*.py` / `browser_camofox.py` / `browser_lightpanda.py`, `mcp_tool*.py`, `delegate_tool*.py`, `code_execution_tool.py`, `cronjob_tools.py`, `memory_tool*.py`, `session_search_tool.py`, `skills_tool*.py` / `skills_hub*.py` / `skills_guard.py`, `tts_tool*.py` (Piper/NeuTTS/KittenTTS/Edge/ElevenLabs), `transcription_*.py`, `wake_word*.py`, `voice_live.py` / `voice_mode.py`, `vision_tools.py`, `approval*.py`, `homeassistant_tool.py`, `send_message_*.py`.
  - Bundled skills (`~/hermes-agent/skills/`, synced verbatim to `~/.hermes/skills/` — **58 skills**):
    - *Apple (4):* `apple-notes`, `apple-reminders`, `findmy`, `imessage`
    - *Autonomous agents (5):* `claude-code`, `codex`, `computer-use`, `hermes-agent`, `opencode`
    - *Creative (10):* `architecture-diagram`, `ascii-video`, `baoyu-infographic`, `claude-design`, `design-md`, `humanizer`, `manim-video`, `p5js`, `popular-web-designs`, `songwriting-and-ai-music`
    - *DevOps & Email (3):* `sdlc-review`, `email-inbox-triage`, `himalaya`
    - *Media & Notes (4):* `gif-search`, `songsee`, `youtube-content`, `obsidian`
    - *Productivity (14):* `airtable`, `box`, `document-to-action-items`, `docx`, `google-workspace`, `maps`, `meeting-action-items`, `notion`, `pdf`, `powerpoint`, `product-price-monitor`, `teams-meeting-pipeline`, `weekly-review-planning`, `xlsx`
    - *Research & Social (5):* `arxiv`, `competitor-news-monitor`, `grounded-citations`, `llm-wiki`, `xurl`
    - *Software Dev & Web (13):* `codebase-inspection`, `dogfood`, `github`, `hermes-agent-skill-authoring`, `inspecting-hermes-desktop-dom`, `node-inspect-debugger`, `python-debugpy`, `requesting-code-review`, `simplify-code`, `spike`, `systematic-debugging`, `test-driven-development`, `blocked-page-recovery`
  - Optional skills (`~/hermes-agent/optional-skills/`): **150** extra unactivated skills (`comfyui`, `stocks`, `polymarket`, `docker-management`, `watchers`, `antigravity-cli`, etc.).
- `~/.claude/skills/` (**57** items): `gstack` engineering/QA/design suite (`autoplan`, `browse`, `cso`, `design-*`, `plan-*-review`, `qa`, `retro`, `review`, `ship`, etc.) plus `setup-gbrain` and `sync-gbrain`.
- `~/starnet` (`androoAGI/starnet`): Node sidecar (`sidecar/index.js` `:8787`, `loop.js`, `providers/`, `capability/`, `tools/`, `channels/`, `mcp/`, `cron*.js`, `permissions.js`, `halt.js`), vanilla JS canvas station (`frontend/`), frozen `shared/events.js`, and deleted/excluded Tauri shell.
- `~/llmfit`: Rust hardware-profiler & model-compatibility engine (`~/.local/bin/llmfit`).
- `~/fix-jarvis.sh` & `~/install-hermes.sh`: Chromebook repair script for `jarvis-x` and upstream Hermes installer.

---

## 3. Git Repositories Under `~/` (Sanitized)

| Local Path | Remote URL | Branch | Last Commit | Working Tree |
|---|---|---|---|---|
| `~/jarvis` | *(none — not a git repo)* | — | — | — |
| `~/reference/*` | *(none — extracted zips)* | — | — | — |
| `~/jarvis-x` | `https://github.com/ahmedyidris/jarvis-x.git` | `master` | `99652aa` (2026-09-24) `feat(api): OpenAI-compatible /v1/chat/completions + /v1/models` | 1 untracked file (`docs/HANDOFF_2026-09-24.md`); also contains gitignored local `.agents/`, `.claude/skills/`, `code/engineer/`, `code/reply/`? *(note: untracked/ignored items not shown in `git status -sb`)* |
| `~/my-second-brain` | `https://github.com/ahmedyidris/my-second-brain.git` | `master` | `9a69b5b` (2026-09-24) `ingest: Jarvis X / StarNet technical handoff (2026-09-24)` | Clean |
| `~/hermes-agent` | `https://github.com/NousResearch/hermes-agent.git` | `main` | `8a92051f20` (2026-09-19) `Merge pull request #116328 from NousResearch/fix/boa-w3-new-reports-cron-codex` | Clean |
| `~/starnet` | `https://github.com/androoAGI/starnet.git` | `feat/harness-backend` | `658dc7ce9` (2026-09-24) `fix(openai-compatible): sanitize message objects to OpenAI schema` | Ahead 1; 4 local edits/backups (`.gitignore`, `scripts/prepare-node.mjs`, `*.bak.*`) |
| `~/llmfit` | `https://github.com/AlexsJones/llmfit.git` | `main` | `2ac77f5` (2026-09-19) `chore(main): release 1.1.16 (#1032)` | Clean |
| `~/Wikipedia` | `https://github.com/ahmedyidris/Wikipedia.git` | `main` | `b16b6e8` (2026-09-27) `Update draft with deep research on 1988 Seoul and career legacy` | Unchecked *(non-Jarvis repo)* |

---

## 4. Installed Python Packages & Model Caches (with Sizes)

### 4.1 Python Environments
- **`~/venv-ai` (Python 3.11.16 — `3.7 GB` total on disk; `266` packages, `3,605.6 MB` measured via `.dist-info/RECORD`):**
  - **ML / Core Runtime (`>1.4 GB`):** `torch==2.13.0+cpu` (721.56 MB), `nvidia-cusparselt-cu13==0.8.1` (223.12 MB), `llvmlite==0.49.0` (172.07 MB), `scipy==1.17.1` (136.33 MB), `ctranslate2==4.8.1` (133.10 MB), `transformers==4.42.4` (84.30 MB), `numpy==1.26.4` (74.39 MB), `sympy==1.14.0` (72.01 MB), `onnxruntime==1.28.0` (55.98 MB), `scikit-learn==1.9.0` (46.02 MB), `numba==0.67.0` (30.98 MB), `torchcodec==0.15.0+cpu` (6.55 MB), `torchaudio==2.11.0+cpu` (2.43 MB), `cuda-toolkit==13.0.3.0` (0.02 MB).
  - **Speech / Audio / Video (`~570 MB`):** `gruut_lang_{es,de,en,fr}` (265.34 MB combined), `av==18.0.0` (100.93 MB), `imageio-ffmpeg==0.6.0` (76.22 MB), `piper-tts==1.6.0` (44.31 MB), `espeakng-loader==0.2.4` (19.46 MB), `elevenlabs==2.63.0` (16.26 MB), `misaki==0.9.4` (14.77 MB), `soundfile==0.14.0` (3.67 MB), `ImageIO==2.37.4` (2.42 MB), `librosa==0.11.0` (1.98 MB), `faster-whisper==1.2.1` (1.44 MB), `moviepy==2.2.1` (0.81 MB), `kokoro==0.9.4` (0.19 MB), `kokoro-tts==2.3.1` (0.14 MB), `voicetut-tts==0.1.1` (0.13 MB), `kokoro-onnx==0.3.9` (0.05 MB).
  - **NLP / PDF / Vector / Data (`~610 MB`):** `SudachiDict-core==20260723` (207.41 MB), `spacy==3.8.15` (111.92 MB), `pandas==1.5.3` (66.03 MB), `pymupdf==1.28.2` (63.97 MB), `chromadb==1.5.9` (62.83 MB), `pymupdf-layout==1.28.2` (51.18 MB), `jieba==0.42.1` (41.08 MB), `matplotlib==3.11.1` (35.24 MB), `blis==1.3.3` (33.51 MB), `babel==2.18.0` (30.03 MB), `fonttools==4.63.0` (25.98 MB), `pillow_heif==1.7.0` (25.93 MB), `pillow==12.3.0` (20.16 MB), `thinc==8.3.13` (15.54 MB), `en_core_web_sm==3.8.0` (14.55 MB), `networkx==2.8.8` (14.49 MB), `nltk==3.10.2` (12.87 MB), `tokenizers==0.19.1` (11.53 MB), `lxml==6.1.1` (11.32 MB).
  - **Web / Agent / Cloud / Misc (`~280 MB`):** `kubernetes==36.0.3` (77.48 MB), `nemo-relay==0.8.4` (24.10 MB), `botocore==1.42.97` (20.10 MB), `tensorboard-data-server==0.7.2` (19.86 MB), `grpcio==1.83.0` (17.52 MB), `cryptography==50.0.0` (14.82 MB), `uvloop==0.22.1` (12.97 MB), `hf-xet==1.6.0` (11.93 MB), `tensorboard==2.21.0` (10.48 MB), `pycryptodome==3.23.0` (8.83 MB), `firecrawl-anydoc==0.2.4` (8.01 MB), `aiohttp==3.14.3` (7.37 MB), `openai==2.24.0` (7.23 MB), `pydantic_core==2.46.4` (4.99 MB), `huggingface_hub==0.36.2` (4.56 MB), `pydantic==2.13.4` (3.79 MB), `pytest==9.1.1` (3.02 MB), `python_binance==1.0.37` (2.31 MB), `fastapi==0.141.1` (1.41 MB), `uvicorn==0.52.2` (0.61 MB), `httpx==0.28.1` (0.64 MB), `hermes-agent==0.21.3` (0.05 MB — editable/installed link), plus ~195 smaller transitive libraries (`<5 MB` each).
- **Other Python Installations:**
  - `~/.local/share/pipx` (`669 MB`): `aider-chat` virtualenv.
  - `~/.local/share/uv` (`236 MB`): `cpython-3.11.16` and `cpython-3.14.0` toolchains.

### 4.2 Local Model Weights & Caches
| Location | Model / Artifact | Size |
|---|---|---|
| `~/.cache/huggingface/hub` | **Total HF cache** (`large-v3` 2.9 GB, `base` 142 MB, `tiny` 75 MB, `tiny.en` 75 MB) | **3.2 GB** |
| `~/.ollama/models` | **Total user Ollama store** (`qwen2.5:7b` 4.36 GB, `qwen2.5-coder:7b` 4.36 GB, `qwen2.5:3b` 1.80 GB, `qwen2.5-coder:3b` 1.80 GB, `moondream:latest` 1.62 GB, `nomic-embed-text:latest` 0.26 GB) | **15 GB** |
| `/usr/share/ollama/.ollama/models` | System Ollama model store referenced by `ollama.service` override (`Permission denied` to user inspect) | *(unknown)* |
| `/mnt/shared/MyFiles/voicetut-tts` | `model.safetensors`, tokenizer, reference speaker clips | **2.4 GB** |
| `~/jarvis-x/models/kokoro` | `kokoro-v1.0.onnx` (310.45 MB) + `voices-v1.0.bin` (26.91 MB) | **338 MB** |
| `~/.local/share/piper-tts/voices` | `ar-AE-emirati-female.onnx` (61 MB), `ar_JO-kareem-medium.onnx` (61 MB), `en_GB-alba-medium.onnx` (61 MB), `en_US-amy-medium.onnx` (61 MB) + `.json` configs | **242 MB** |

---

## 5. What Is Running Now (Live Snapshot)

- **Active Systemd & Supervisord Daemons (`systemctl list-units --state=running` + `ps`):**
  - `jarvis-supervisord.service` -> `/usr/bin/supervisord -n -c ~/jarvis-x/config/supervisord.conf` (PID `319`, 30.7 MB RSS), managing:
    1. `hermes-api`: `uvicorn app:app --host 127.0.0.1 --port 8000` (PID `579`, **291.8 MB RSS**, listening `127.0.0.1:8000`).
    2. `tts-worker`: `python code/tts_worker.py` (PID `580`, **254.3 MB RSS**, listening `127.0.0.1:8001` — running in degraded state).
    3. `hermes-agent`: `hermes serve` (PID `578`, **150.8 MB RSS**, listening `127.0.0.1:9119`).
  - `ollama.service` -> `/usr/local/bin/ollama serve` as user `ollama` (PID `296`, **37.3 MB RSS**, listening `127.0.0.1:11434`).
  - `supervisor.service` -> system `/usr/bin/supervisord -n -c /etc/supervisor/supervisord.conf` (PID `322`, 30.8 MB RSS).
  - `cron.service` (PID `291`), `ssh.service` (`:22`), `pipewire` / `wireplumber` / `sommelier` / `cros-garcon` / `maitred` / `vshd` (Crostini container services), and current agent CLI `agy` (PID `1822`, `:39491`/`:41699`).
- **New `~/jarvis` Daemons:** Not running right now (`~/jarvis/logs/*.pid` absent — cleanly stopped after verification).
- **Cron & Timers:**
  - `crontab -l` for `ahmedyidris`: **empty** (`no crontab for ahmedyidris`).
  - `/etc/cron.d`: only `.placeholder` and `e2scrub_all`.
  - `~/.hermes/cron`: empty directory.
  - Systemd timers (7 active): OS maintenance only (`apt-daily*`, `dpkg-db-backup`, `logrotate`, `systemd-tmpfiles-clean`, `e2scrub_all`, `fstrim`).

---

## 6. Status Assessment (Working vs. Half-Built vs. Broken — By File Reading Only)

### Working (Per Source, Configs, Logs & Reports)
- **`~/jarvis` (Jarvis Cell Phase 0–7):** Complete scaffold, Groq client (with offline mode), clip pipeline + watcher, scheduler + digest, manual approval queue, and Yahoo Finance paper trader recorded as verified in [BUILD_REPORT.md](file:///home/ahmedyidris/jarvis/BUILD_REPORT.md) with artifacts present in `data/` and `logs/digest-20261203.txt` and `~/jarvis-clips/drafts/*-highlight.mp4`.
- **`~/jarvis-x` Core API & OpenAI Bridge:** `hermes-api` (`:8000`) and `hermes-agent` (`:9119`) show active `200 OK` / `HERMES_BACKEND_READY` output in `~/jarvis-x/logs/supervisord/`, matching `docs/HANDOFF_2026-09-24.md` (local/fast/smart/quality/frontier tiers, `v1/chat/completions`).
- **`~/jarvis-x` JS Agent Governance & Offline Suites:** `AS_BUILT.md` records `20/20` JS tests (`21` with `test-paper-trading.js` at 23 assertions) and `47/47` `packages/model-gateway` tests passing on the Chromebook.
- **`~/my-second-brain`:** Clean git tree with Karpathy wiki structure (`wiki/index.md`, `log.md`) and prebuilt `graphify-out/` graph (`811` nodes, `1,980` edges).
- **`~/reference/mystic-oasis-core`:** `docs/MYSTIC_OASIS_MASTER_PLAN.md` reports `87` Rust tests + `6` webhook tests + `53` cockpit pytests passing on its original baseline (compiled artifacts are not present inside the extracted zip).

### Half-Built / Unwired / Partially Implemented
- **`~/jarvis-x/code/reply/` (`SystemStatsTool` & `WeatherTool`):** Wired into `reply/engine.py`, but hardcodes `http://127.0.0.1:8002/api/{system,weather}` (`dashboard/serve.sh`), which is **not running** (`ss -tlpn` shows nothing on `:8002`).
- **`~/jarvis-x/code/engineer/`:** Storage & file-intel scans exist locally, but `evidence/storage.py` checks `/mnt/chromeos/MyFiles/Downloads` (absent; shares live under `/mnt/shared/MyFiles/Downloads`) and is not wired into `supervisord`.
- **`~/jarvis-x/code/memory-bitemporal.js` (layers 1–7) & `packages/model-gateway`:** Explicitly documented in `docs/architecture.md` and file headers as **built and tested but deliberately unwired** from `hermes.py` and `agent.js`.
- **`~/jarvis-x/code/verticals/clipper/`, `sentinel/`, `quantum/`, `automation/phase-b/`:** Clipper and Phase B exist as manual/CLI workflows (`schedules.json` references `content-pipeline.js` every 30m, but `code/scheduler.js` is not supervised); `sentinel/` is a Week 1–2 MVP scaffold (`2/5` eval gates failing per `sentinel/README.md`); `quantum/` is deliberately unwired (`0.273` accuracy vs `0.500` baseline).
- **`~/reference/mystic-oasis-core`:** Phase 3 (`tts`/`mic` in Tauri `jarvis-app`) and `M-05` dynamic-regex `.rodata` cleanup remain unfinished per `docs/KNOWN_ISSUES.md`; `super_agent.py` references `~/narmer` and `~/second-brain` (neither path exists at `~/`).
- **`~/reference/gta6-pipeline`:** Contains pre-generated `ep01`–`ep04` storyboards, `.ass` subtitles, and publishing packs, but `02_raw_cloud_renders/` and `models/kokoro/` are absent and `BASE_DIR` hardcodes `/home/ahmedyasin/gta6_pipeline`.
- **`~/my-second-brain/serve_memory.py`:** Minimal 21-line stub shelling out to `basic-memory` (not running, no auth, binds `0.0.0.0:8081`).

### Broken / Degraded (Visible in Files & Logs)
- **`~/jarvis-x` `tts-worker` (`:8001`):** `logs/supervisord/tts-worker.out.log` repeatedly logs `[tts_worker] degraded — model unavailable: No module named 'chatterbox'`; `docs/HANDOFF_2026-09-24.md` confirms `/synthesize` returns HTTP `500` because the ~5 GB `chatterbox-eg` checkpoint is missing and `fix-jarvis.sh` removed a silent stub.
- **`~/jarvis-x` Market Providers (`stooq`, `alphavantage`, `eia`):** `AS_BUILT.md` records `4/4` Stooq symbols failing HTTP 404 (and live check confirmed Stooq now gates downloads behind an HTML JS proof-of-work challenge), while AlphaVantage/EIA serve mock constants without keys.
- **`~/jarvis-x` Legacy Swallowed Tests:** `REMAINING_WORK.md` and `AS_BUILT.md` flag 5 JS test files (`test-accessibility.js`, `test-full-accessibility.js`, `test-voice-accents.js`, `test-voice-full-system.js`, plus earlier data integration) ending in `.catch(console.error)` and exiting `0` regardless of failures.
- **`~/jarvis-x` `code/egtts_engine.py`:** `MODEL_DIR` defaults to `/mnt/chromeos/MyFiles/egtts-v0.1` (absent path) and `bootstrap/requirements-egtts.txt` (Coqui `TTS`) is uninstalled because it breaks on Python >=3.12 and consumes 3–7 GB RAM.
- **`~/starnet`:** `HANDOFF_2026-09-24.md` documents **Bug A** (Groq/Gemini runs die silently or 400 on sidecar, suspect Crostini IPv6/c-ares bug) and **Bug C** (custom `127.0.0.1:8000/v1` fails UI verification); `git status` shows uncleaned `.bak.*` files.
- **Duplicate `~/jarvis` vs `~/jarvis-x` / `~/.ollama` Waste:** `~/jarvis-x` runs 3 Python processes (`~697 MB` total RSS) continuously via systemd while `~/.ollama` holds `15 GB` of user-scoped models unused by `ollama.service` (`/usr/share/ollama/.ollama/models`).

---

## 7. Overlap & Duplication Matrix

| Capability / Domain | `~/jarvis` | `~/jarvis-x` (+ `reference/mystic-oasis`) | `~/reference/mystic-oasis-core` | `~/my-second-brain` | `~/reference/gta6-pipeline` | `~/hermes-agent` + `~/.hermes` | `~/starnet` | `~/.claude/skills` (`gstack`) |
|---|---|---|---|---|---|---|---|---|
| **Core Chat / Agent Loop** | `jarvis/brain.py` | `app.py` + `hermes.py` + `code/agent.js` + `code/reply/` | `jarvis_agent.py` + `super_agent.py` + `jarvis-app` | — | — | `run_agent.py` + `cli.py` + `hermes serve` (`:9119`) | `sidecar/loop.js` + `index.js` (`:8787`) | — |
| **Model Router / Gateway** | `jarvis/brain.py` (Groq + fallback) | `code/router.{js,py}` + `code/providers/registry.js` + `packages/model-gateway/` | `compute_router.rs` + `python/ai_bridge/` | — | `auto_studio.py` (`detect_ollama_model`) | `agent/provider_registry.py` + `agent/*_adapter.py` | `sidecar/providers/*` | — |
| **Clip / Video Pipeline** | `jarvis/clipper.py` + `watch_clips.py` | `code/verticals/clipper/` + `automation/phase-b/` | — | — | `auto_studio.py` + `daemon.py` + `compile_weekly.py` | `skills/media/youtube-content` + `optional-skills/creative/*` | — | — |
| **Voice (STT / TTS)** | `faster-whisper` in `clipper.py` | `code/{stt,tts,egtts}_engine.py` + `tts_worker.py` + `kokoro.js` + `voice*.js` | `voice/{stt,tts}_engine.py` | — | `auto_studio.py` (`kokoro_onnx` + `faster-whisper`) | `tools/tts_tool*.py` + `transcription_*.py` + `wake_word*.py` | `frontend/app/voice.js` | — |
| **Scheduler / Daemons** | `jarvis/scheduler.py` + `start.sh`/`stop.sh` | `code/scheduler.js` + `supervisor.js` + `config/supervisord.conf` | `overnight_research.py` | — | `daemon.py` + `gta6-studio.service` | `cron/` + `tools/cronjob_tools.py` | `sidecar/cron*.js` | — |
| **Safety / Approval Gate** | `jarvis/approvals.py` (`approvals/pending->approved`) | `code/guard.js` + `validate.js` + `.jarvis-x-STOP` + `logs/queue.jsonl` | `action_gate.rs` + `network_gate.rs` + `oasis-brand/tests/leak.rs` | — | — | `tools/approval*.py` + `write_approval.py` + `agent/estop.py` | `sidecar/permissions.js` + `halt.js` | `careful`, `freeze`, `guard` |
| **Memory / Second Brain** | `data/*.json` + `logs/digest-*.txt` | `hermes.py` (`~/.hermes/state.db`) + `code/memory*.js` | `genesis_rag.py` + `vault.rs` | `raw/` + `wiki/` + `graphify-out/` + `serve_memory.py` | `trends_vault.db` | `hermes_state*.py` + `tools/memory_tool*.py` + `skills/research/llm-wiki` | `sidecar/context.js` + `memcore.js` | `setup-gbrain`, `sync-gbrain` |
| **Diagnostics / Host Audit** | — | `code/engineer/` + `dashboard/poll_system_stats.py` + `code/selfdebug.js` | `crates/oasis-core` + `oasis-exposure` + `oasis-engineer` | — | — | `tools/env_probe.py` + `agent/battery.py` | — | `health`, `cso` |
| **Paper Trading / Markets** | `jarvis/paper_trader.py` | `code/paper-trading.js` + `market-*.js` + `trade-advisor.js` | — | — | — | `optional-skills/finance/{stocks,polymarket}` | — | — |
| **Coding / Design / Browser Skills** | — | `.agents/skills/` (17 UI/design skills) + `.claude/skills/` | `infrastructure/local-llm-mcp/` | `agent/skills/` (`agent-browser`, `arabic-design`, `caveman`, `karpathy-guidelines`, `ui-ux-pro-max`, `graphify`) | — | `~/.hermes/skills/` (58 skills incl. `llm-wiki`, `obsidian`, `dogfood`, `systematic-debugging`, `test-driven-development`) | — | `~/.claude/skills/` (55 `gstack` skills: `browse`, `qa`, `review`, `cso`, `design-*`, `plan-*`) |

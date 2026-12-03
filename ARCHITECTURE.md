# Jarvis (Jarvis Cell) — Unified Reference Architecture & Porting Blueprint

**Status:** Stage 1 Read-Only Architecture Audit  
**Target Host:** ChromeOS Chromebook with **Developer Mode ON**, Linux Container (Crostini / Debian 13 `trixie`, `x86_64`, 14 GB RAM, 0 B swap, no discrete GPU, ~9.9 GB free disk on 72 GB container volume)  
**Reference Sources Analyzed (`~/reference/`, unmodified):**
1. `mystic-oasis` (`~/reference/mystic-oasis/mystic-oasis-master` — from `mystic-oasis-master.zip`)
2. `mystic-oasis-core` (`~/reference/mystic-oasis-core/mystic-oasis-core-main` — from `mystic-oasis-core-main.zip`)
3. `my-second-brain` (`~/reference/my-second-brain/my-second-brain-master` — from `my-second-brain-master.zip`)
4. `gta6-pipeline` (`~/reference/gta6-pipeline/gta6-pipeline-main` — from `gta6-pipeline-main.zip`)

*(Note on archive discovery: `/mnt/chromeos/MyFiles/Downloads` did not exist directly in this container; ChromeOS shared storage is mounted at `/mnt/shared/MyFiles/Downloads` with `/mnt/chromeos/shared -> /mnt/shared`, where all four zip archives were found.)*

---

## 1. Executive Vision: Jarvis (Jarvis Cell)

The four reference repositories represent an evolutionary trail across two machines (an ASUS Chromebook under Crostini and a Lenovo Y50-70 under Omarchy Linux):

- **`mystic-oasis` (`jarvis-x`)** built the multi-system personal AI prototype: FastAPI + React PWA cockpit, Node.js safety-gated autonomy loop, voice engines, paper trading, bitemporal memory, and batch video verticals.
- **`mystic-oasis-core` ("Narmer" / Mystic Oasis / Edfu)** moved security, telemetry, diagnostics, encrypted vault storage, and network gating into compiled Rust crates and Tauri apps, paired with Python ReAct/RAG/voice bridges and an MCP local-LLM server.
- **`my-second-brain`** replaced heavy vector-DB RAG with Karpathy's Markdown LLM Wiki (`raw/` + `wiki/` + `index.md` + `log.md`), Graphify AST graphs, and operational notes (including Crostini networking bugs).
- **`gta6-pipeline`** built a specialized 3-node video production factory (Reddit trends -> Ollama storyboard -> external GPU renders -> Kokoro TTS + `faster-whisper` karaoke `.ass` subtitles -> FFmpeg dual masters + publishing metadata).

**Jarvis (Jarvis Cell)** unifies these into a **single lean, Python-first + optional-Rust-sidecar autonomous cell** anchored in `~/jarvis`. Instead of running overlapping supervisord daemons, heavy local LLMs, Electron/Tauri shells, and MoviePy renderers simultaneously on a fanless/no-GPU Chromebook, Jarvis Cell routes reasoning through **$0 free cloud APIs (Groq primary, Gemini/OpenRouter fallback)** with local CPU models (`faster-whisper` `base`/`tiny`, `piper-tts`, optional tiny Ollama) strictly sized for 14 GB RAM.

---

## 2. Project-by-Project Analysis

### 2.1 Mystic Oasis (`~/reference/mystic-oasis/mystic-oasis-master`)

- **What it does:** A sprawling monolithic personal AI OS ("Jarvis X") combining conversational web/voice chat, a guarded Node.js autonomous agent/scheduler, paper-trading & market intelligence, bitemporal fact memory, and short-form video production. It also houses two separate non-Jarvis subdirectories (`sentinel/`, a LangGraph incident-response copilot, and `quantum/`, a PennyLane VQC intent-routing benchmark).
- **Architecture & Key Modules:**
  - **System 1 — Web Chat & Voice Cockpit:**
    - `app.py` (1,203 lines, FastAPI) + `web/` (React 19 + Vite + Tailwind + `vite-plugin-pwa`).
    - `hermes.py` (588 lines, `HermesCore`): SQLite conversation history (`~/.hermes/state.db`), regex `<think>` stripping, dynamic `_module_index()`, market context injection, and `code/router.py` tier resolution.
    - Voice stack: `code/stt_engine.py` (`faster-whisper`, defaulted to `large-v3`), `code/tts_engine.py` (`piper-tts`, `kokoro`, `ar_eg_egtts`), `code/egtts_engine.py` (Coqui XTTS-v2 Egyptian Arabic voice cloning), `code/tts_worker.py` (resident FastAPI worker on `:8001` for 5 GB `chatterbox-eg`), `code/voice.js`, `code/voice-router.js`, `code/arabic_text.py`.
  - **System 2 — JS Autonomous Agent & Governance Loop:**
    - `code/agent.js` (interactive) + `code/scheduler.js` (unattended, read-only only; mutating proposals queue to `logs/queue.jsonl`).
    - `code/supervisor.js` (AVO-derived stagnation detector reading `logs/scheduled.jsonl` and subtracting stagnant goals).
    - `code/validate.js` (structural schema gate) + `code/guard.js` (`.jarvis-x-STOP` kill switch + append-only `logs/actions.jsonl` with `origin` and `actor` provenance) + `code/lib.js` (`execute()`) + `code/exec.js` (symlink-safe path jail) + `code/shell.js` (allowlisted `spawnSync`).
    - `code/router.js` + `code/gemini.js` + `code/local.js` + `config/routing.json`; unwired `packages/model-gateway/` (47/47 unit tests for multi-provider circuit-breaking/budgets).
    - Trading & Memory: `code/paper-trading.js` (`PaperBook`, zero network calls, risk sizing `riskPerTrade / stopLoss`, daily loss lockout), `code/market-collect.js`, `code/market-analyst.js`, `code/trade-advisor.js`, and 7-layer bitemporal memory (`code/memory-bitemporal.js`, `memory-embed.js` using `nomic-embed-text`, `memory-policy.js`, `memory-repair.js`, `memory-sweep.js`, `memory-inbox.js`).
  - **System 3 — Media Verticals:**
    - `automation/phase-b/*_generator.py` + `video_renderer.py` (MoviePy 1080x1920 MP4 rendering with sourced facts), plus `code/verticals/clipper/` (`ingest.py`, `transcribe.py`, `score.py`, `render.py` — local clipping with `approved=False` manifests).
  - **Ops:** `config/supervisord.conf` + `config/jarvis-supervisord.service` + `bootstrap/install.sh`.

### 2.2 Mystic Oasis Core (`~/reference/mystic-oasis-core/mystic-oasis-core-main`)

- **What it does:** The compiled security, diagnostics, encrypted storage, and commercial packaging core ("Narmer" -> "Mystic Oasis" / "Oasis Engineer" / "Edfu"), designed to enforce hard invariants (zero cloud leaks, zero wildcards, encrypted local vault, typed default-deny actions) and expose a Schema v1 JSON IPC contract (`scan --json`) to external cockpits.
- **Architecture & Key Modules:**
  - **Rust Workspace (`Cargo.toml`):**
    - `crates/oasis-core/src/`: `lib.rs` (`ScanReport`, `OnceLock<Regex>` PII redaction), `rules.rs` (`F-001`..`F-013` findings, plain-text EN/AR lessons, dry-run fix recipes), `action_gate.rs` (default-deny `ActionPolicy`, `ReadOnlyAction` vs `AllowlistedFixId` + `ApprovalToken`), `vault.rs` (`Aes256Gcm` + `Argon2` encrypted `The Chest`, strict credential vs compute namespace isolation), `compute_router.rs` (3-tier cascade: `Tier1EcosystemFree` -> `Tier2GlobalFree` -> `Tier3LocalSovereign` gated by `NetworkGate`), `network_gate.rs` (Sovereign Mode egress blocker), `p2p_mesh.rs` & `p2p_mdns.rs` (BLE proximity frames & LAN mesh stubs), `storage.rs` (cache watermarks & eviction), `file_intel.rs`, `merge_engine.rs`, `security_check.rs`, `profiler.rs`, `telemetry_gate.rs`, `support_report.rs` (X25519 `.oasisrep` bundles).
    - `crates/oasis-exposure/src/lib.rs`: Parses `/proc/net/tcp` and `/proc/net/tcp6` without raw sockets to flag `0.0.0.0`/`::` LAN exposure.
    - `crates/oasis-brand/` & `tests/leak.rs`: Build-time TOML brand embedding (`brands/{oasis,jarvis,edfu,oasis_operator}.toml`) and binary `.rodata` string-leak verification.
    - `crates/oasis-cli/` & `crates/oasis-report/`: CLI runner + offline HTML report generator.
    - Binaries: `apps/oasis-engineer` and `apps/oasis-operator`.
  - **Desktop GUIs (excluded from workspace root):** `jarvis-app/` and `edfu-app/` (Tauri v2 apps wrapping `oasis-core` + PWA frontend, calling `reqwest` / Ollama).
  - **Python Agents & Bridges:** `jarvis_agent.py`, `super_agent.py` (adds DuckDuckGo `ddgs` + `Playwright` Chromium browsing + file reads), `genesis_agent.py`, `genesis_rag.py` (`basic-memory` + `~/Downloads` fallback + `scan_report.json` context), `overnight_research.py`, `python/ai_bridge/`, `voice/stt_engine.py`, `voice/tts_engine.py`.
  - **Infrastructure & Web:** `infrastructure/local-llm-mcp/` (Node stdio MCP server providing 17 file-aware local LLM tools), `infrastructure/llm-pentest/`, `scripts/ports_check.sh` & `scripts/prove.sh`, and `cloudflare-pages/` + `site/` static landing/checkout pages.

### 2.3 My Second Brain (`~/reference/my-second-brain/my-second-brain-master`)

- **What it does:** A persistent personal knowledge vault implementing Andrej Karpathy's **LLM Wiki** pattern alongside a static AST/relationship knowledge graph and a lightweight HTTP search bridge, serving as long-term compounding memory across sessions.
- **Architecture & Key Modules:**
  - **Three-Layer Wiki Schema (`CLAUDE.md`, `AGENTS.md`):**
    1. `raw/`: Immutable source notes, setup logs, and historical plans (never edited by agents).
    2. `wiki/`: AI-curated Markdown pages (`kebab-case.md`) with YAML frontmatter (`title`, `tags`, `sources`, `related`, `last_updated`), bidirectional `[[wikilinks]]`, `wiki/index.md` routing catalog (read first on every query instead of vector RAG), append-only `wiki/log.md`, and `wiki/audits/`.
    3. Schema & Skills: `agent/skills/` (`agent-browser`, `arabic-design`, `caveman`, `find-skills`, `karpathy-guidelines`, `ui-ux-pro-max`) and `skills-lock.json`.
  - **Structural Knowledge Graph (`graphify-out/`):**
    - `GRAPH_REPORT.md` + `graph.json` + `graph.html` + `cache/` — indexes 55 files into 811 nodes, 1,980 edges, and 63 communities at 0 token cost for structural queries (`graphify query/path/explain`).
  - **HTTP Memory Bridge (`serve_memory.py` + `Dockerfile`):**
    - Minimal 21-line FastAPI server (`POST /api/memory/search`, `GET /health`) wrapping `subprocess.run(["basic-memory", "search", ..., "--project", "second-brain"])`, configured to bind `0.0.0.0:8081`.
  - **Captured Chromebook Intelligence:** Documents real operational gotchas such as `wiki/ipv6-dns-truncation-crostini.md` and hardware mismatches between Lenovo Y50-70 specs and the Crostini Chromebook.

### 2.4 GTA 6 Pipeline (`~/reference/gta6-pipeline/gta6-pipeline-main`)

- **What it does:** A niche, $0-budget automated short-form and weekly long-form video studio engineered to turn trending Reddit `r/GTA6` topics into 62-second TikTok masters, 28-second YouTube Shorts/Whop cuts, and 8+ minute weekly compilations with burned neon karaoke captions and synthwave backing tracks.
- **Architecture & Key Modules:**
  - **Trend Ingestion (`scrape_trends.py`):** Fetches `r/GTA6/top/.rss?t=week` Atom feed and stores deduplicated topics in SQLite (`01_trends_and_scripts/trends_vault.db`).
  - **Production Engine (`auto_studio.py`):**
    1. Prompts local Ollama (`llama3.2:3b` / `qwen2.5-coder:3b`) for a 12-scene JSON storyboard (`narration`, Flux `image_prompt`, Wan 2.1/Kling `motion_prompt`).
    2. Synthesizes narration with `kokoro_onnx` (`am_adam`, `kokoro-v0_19.onnx` + `voices.bin`, ~311 MB).
    3. Generates word-level `.ass` karaoke subtitles via `faster-whisper` (`base.en`, `word_timestamps=True`, `PlayResX=1080`, `PlayResY=1920`).
    4. Normalizes cloud-rendered clips to 60 fps `1080x1920` (cropping watermarks from `scale=1160:2060`), mixes ambient synthwave (`assets/audio/music/`), burns `.ass` subtitles, and encodes 62s (`>60s` TikTok threshold) + 28s masters using `h264_nvenc` or `libx264` fallback.
  - **External Cloud Offload (`gta6_wan21_comfyui_kaggle.ipynb`):** Kaggle Dual-T4 (32 GB VRAM) notebook running WanGP / ComfyUI over a Cloudflare tunnel (`pycloudflared`), plus manual copy-paste workflow for web generators (Veo 3, Kling, Hailuo, PixVerse) via `web_hub.py` (`HTTPServer` port `8888`) and Syncthing/Tailscale (`setup_mesh.sh`).
  - **Automation & Packaging (`daemon.py`, `prep_publishing.py`, `compile_weekly.py`, `dashboard.py`, `gta6-studio.service`):** Polls `02_raw_cloud_renders/` for >=6 stable MP4s, builds masters, generates clickbait A/B titles + hashtags + pinned links (`publishing_tracker.csv`), stitches 8+ masters into 8-minute YouTube compilations with chapter markers, and runs under `systemd --user`.

---

## 3. Chromebook Compatibility Audit (14 GB RAM, Crostini + Developer Mode ON)

Running these four repos unmodified on this Chromebook (14 GB RAM with ~9.3 GB baseline OS/container usage leaving ~4.8–4.9 GB free, 0 B swap, ~9.9 GB free disk, no GPU, Debian 13 Crostini VM even with Developer Mode ON on the ChromeOS host) hits five classes of failures:

### 3.1 Memory Exhaustion & OOM Crashes (14 GB RAM Ceiling, 0 Swap)
- **Local TTS & STT weight bloat:**
  - `mystic-oasis/code/tts_worker.py` loads a **~5 GB `chatterbox-eg` PyTorch model** into resident RAM (~75s startup).
  - `mystic-oasis/code/egtts_engine.py` loads Coqui XTTS-v2 holding **3–7 GB RAM** (90–220s cold load).
  - `mystic-oasis/code/stt_engine.py` & `mystic-oasis-core/voice/stt_engine.py` default to `faster-whisper` **`large-v3`** (2.9 GB model on disk, heavy RAM/CPU spike per decode).
- **Local LLM + Embedding concurrency:** Pulling/running `qwen2.5:7b`, `SILMA-9B`, `moondream` (1.7 GB), and `nomic-embed-text` via Ollama on CPU-only DDR3 RAM consumes 4–8+ GB alone; `supervisord.conf` running `tts-worker` + `hermes-api` + `hermes-agent` + `ollama` + `Playwright` Chromium (`super_agent.py`) simultaneously will trigger Linux OOM kills.
- **Tauri + Vite dev servers:** Running Vite dev servers (`npm run dev`) alongside Rust `cargo build` (unless capped at `-j 2`) saturates RAM and swaps/freezes the container.

### 3.2 Storage Exhaustion (~9.9 GB Free Disk)
- `mystic-oasis/bootstrap/requirements-venv-ai.txt` pulls multi-GB wheels (`torch`, `cuda-toolkit==13.0.3.0` on a no-GPU box, `transformers`, `spacy`, `moviepy`, `matplotlib`).
- Ollama's newer binary bundle alone costs **~2.1 GB** (`/usr/local/lib/ollama` observed in `mystic-oasis/AS_BUILT.md`), plus GGUF model pulls (`4–10+ GB` combined), `faster-whisper-large-v3` (`2.9 GB`), Kokoro ONNX (`311 MB`), Rust `target/` debug artifacts, `node_modules/`, and 60 fps `1080x1920` video intermediates (`gta6-pipeline`).

### 3.3 CPU-Only Latency & Encoding Bottlenecks
- `gta6-pipeline/auto_studio.py` checks for `h264_nvenc` (absent) and falls back to `libx264 -b:v 6M` at **`1080x1920` @ 60 fps** with `.ass` subtitle burn-in and multi-stream `amix`, while `mystic-oasis/automation/phase-b/video_renderer.py` uses **MoviePy** at `1080x1920` — both crawl on Chromebook CPU compared to direct `ffmpeg` `720x1280` `veryfast`.
- `egtts_engine.py` runs **3–10x slower than real-time** on CPU (15–90s per sentence warm, up to ~5 min cold), making voice-first conversation unusable.
- `faster-whisper large-v3` takes **~34s per 40s audio** on CPU (per `stt_engine.py` comment), too slow for conversational voice turns.

### 3.4 Crostini VM Boundary & Debian 13 Breakages
- **Crostini IPv6 DNS Truncation Bug (`my-second-brain/wiki/ipv6-dns-truncation-crostini.md`):** Crostini prefers IPv6 DNS, which truncates POST bodies to Cloudflare-fronted APIs (`api.groq.com`, OpenRouter). `bootstrap/install.sh` and `jarvis-supervisord.service` expect `sudo` fixes to `/etc/gai.conf` and `/etc/systemd/system/`, while Node.js `https` (using c-ares) ignores `NODE_OPTIONS=--dns-result-order=ipv4first`.
- **Python 3.13 vs 3.11 Clash:** Debian 13 ships Python 3.13.5 (PEP 668 externally-managed). `requirements-egtts.txt` (Coqui `TTS`) explicitly breaks on Python `>=3.12`; `gta6-pipeline/web_hub.py` imports stdlib `cgi` (removed in Python 3.13); `requirements-venv-ai.txt` has documented `kokoro-onnx` vs `numpy==1.26.4` solver conflicts.
- **Crostini VM Isolation (Even With Host Developer Mode ON):**
  - Inside Crostini (`termina` VM), the Linux container still sees virtualized hardware unless explicitly bridged from the ChromeOS host shell: `mystic-oasis-core`'s `AllowlistedFixId` (`EnableHostFirewall`, `RestrictRiskyPorts`), host root-password age (`F-010`), host SSH audit (`F-011`), bare-metal CPU thermal sensors (`F-012`), and raw BLE/HCI proximity beacons (`p2p_mesh.rs`) do not reach the ChromeOS host kernel automatically from inside Crostini.
  - Hardcoded paths across repos break out of the box: `/home/ahmedyasin/gta6_pipeline`, `~/narmer`, `~/second-brain`, `~/jarvis-x`, and `EGTTS_MODEL_DIR=/mnt/chromeos/MyFiles/egtts-v0.1` (ChromeOS mounts shares under `/mnt/shared/MyFiles/`).
  - `/usr/bin/piper` on Debian is a GTK mouse config tool (`tts_engine.py` had to resolve `piper` via `sys.executable.parent`).
  - Crostini audio input (`arecord`/`pw-record`) requires ChromeOS mic toggle; browser `getUserMedia` over non-HTTPS origins fails unless served on `localhost` or Tailscale HTTPS.

### 3.5 Security, Reliability & Upstream Data Breakages
- `mystic-oasis/code/guard.js` is cooperative convention only (bypassable by any raw `fs` or `subprocess` call).
- `mystic-oasis/app.py` documents that baking `VITE_JARVIS_API_TOKEN` into the frontend bundle exposes it to anyone loading the page.
- `my-second-brain/serve_memory.py` and `gta6-pipeline/web_hub.py` bind `0.0.0.0` / `HTTPServer` with zero authentication.
- `mystic-oasis/code/providers/stooq-provider.js` (and `Stooq` CSV fetches) fail or hit HTML anti-bot JS proof-of-work gates (`/__verify`), while `AlphaVantage` / `EIA` fail without API keys.
- `gta6-pipeline` relies on Kaggle notebooks + manual Dolphin{anty} anti-detect browser cycling for Veo/Kling/TikTok, which breaks full unattended autonomy and conflicts with safe automation rules.

### 3.6 Developer Mode (ON): Root & Open System Partition Proposals vs. Brick/Wipe Risks

Because **Developer Mode is ON**, you have (a) `sudo`/root inside the Crostini container and (b) root shell access (`VT2` / `chronos` + open/modifiable A/B rootfs & stateful partitions if rootfs verification is disabled) on the ChromeOS host. Everything below is listed as **proposals only** — **no system changes should be made autonomously**, and Jarvis Cell should stay strictly inside `~/jarvis` user space by default.

#### Proposals: What Root & Open Partitions Could Enable (Proposals Only)
1. **True OS-Level Egress Lock (`NetworkGate` / `AllowlistedFixId`):**
   - *Proposal:* Use host/container `nftables` or `iptables` rules (with an explicit allowlist for loopback `127.0.0.1`, Tailscale `100.64.0.0/10`, and configured free API endpoints) so Sovereign Mode is enforced by the kernel packet filter rather than cooperative Python checks.
2. **System-Wide DNS & Service Persistence:**
   - *Proposal:* Apply `precedence ::ffff:0:0/96 100` in container `/etc/gai.conf` for system-wide IPv4 preference (complementing Jarvis Cell's user-space IPv4 socket fix), and optionally register a `systemd` service inside Crostini (`jarvis.service`) or a ChromeOS host Upstart job (if rootfs is unlocked) so Jarvis starts automatically without manual `./start.sh`.
3. **Real Bare-Metal Telemetry for `oasis-engineer` (`F-008`..`F-013`):**
   - *Proposal:* Expose read-only ChromeOS host hardware telemetry (`hwmon` CPU temperatures, `power_supply`/EC battery health, NVMe/eMMC SMART wear, host `ss -tlpn` sockets, and `zram` swap headroom) to `jarvis/diagnostics.py` via a narrow read-only status script instead of seeing only Crostini VM stubs.
4. **Memory & Render Performance Tuning (`zram` & Native Storage):**
   - *Proposal:* Tune container/host `zram` swap compression safely (reducing OOM risk when running `faster-whisper` + `ffmpeg` on 14 GB RAM) or store large Whisper models / clip archives on a dedicated external USB/SD partition or unencrypted host staging path to relieve the 72 GB container volume (~9.9 GB free).
5. **Host Audio & Hardware Push-to-Talk Bridge:**
   - *Proposal:* Bridge ChromeOS CRAS/ALSA audio capture and a global keyboard shortcut directly to Jarvis Cell's `voice_turn` endpoint, avoiding browser-tab focus limits, or add an awake/render lock (`powerd` inhibit) during long `ffmpeg` encodes.

#### CRITICAL: Actions That Could Brick or Wipe This Chromebook (Permanently Forbidden for Autonomous Execution)
Any autonomous tool or script MUST be **hard-blocked** (never executed automatically, never surfaced as a casual fix) from touching the following:

| Danger Zone | Mechanism | Consequence |
|---|---|---|
| **Boot Verification / Dev-Mode Exit (`crossystem`, Spacebar at boot)** | Toggling `crossystem disable_dev_request=1` or rebooting into a non-Dev state | **Instant full Powerwash / wipe** of the stateful partition — permanently deletes Crostini VMs, `~/jarvis`, `~/.config/jarvis/.env`, `~/jarvis-clips`, and local Downloads. |
| **Firmware, SPI Flash, EC & GBB (`flashrom`, `futility`, `vboot`, `gbb_utility`, `ectool` writes)** | Writing BIOS/RO/RW firmware, modifying GBB boot flags, or flashing Embedded Controller registers | **Permanent hardware brick** (device fails to POST/boot without an external hardware SuzyQable/CCD or chip programmer). |
| **ChromeOS A/B Kernel/Root Partitions (`make_dev_ssd.sh`, `ROOT-A`/`KERN-A`, `/etc` on host rootfs)** | Disabling rootfs verification and corrupting host init/Upstart, `fstab`, `dbus`, `session_manager`, or kernel cmdline | **Unbootable OS** requiring full ChromeOS Recovery USB re-imaging (**wipes all local data**). |
| **Stateful Partition & Crostini VM Disk (`mmcblk0p1`/`nvme0n1p1`, `/mnt/stateful_partition`, `crosvm`/`termina` images)** | Repartitioning, resizing, formatting, or raw writes/deletions inside `/mnt/stateful_partition` or `/home/chronos` | **Stateful corruption -> automatic Powerwash wipe** on reboot, destroying all user accounts and Linux containers. |
| **Unchecked Host Firewall / `cras` / `shill` Edits** | Pushing bad `iptables`/`nftables` rules or breaking ChromeOS `shill`/`cras`/`powerd` configs | **Network/audio/login lockout** cutting off Wi-Fi, Crostini VM bridge, or Tailscale access until manually repaired via VT2. |

**Mandatory Guardrail Rule for Jarvis Cell:** Keep Jarvis confined to non-root Crostini user space (`~/jarvis` + `~/jarvis-clips`). Any future Developer-Mode host integration must use **read-only probes** (`F-001`..`F-013` inspection only) or strictly scoped, user-reviewed container configs — and **firmware, bootloader, partition-table, `crossystem`, and `ROOT-A`/`KERN-A`/stateful-partition mutations must remain permanently forbidden (`CONSTITUTION.md` §IV), even behind `approvals/`**.

---

## 4. Target Design: Making Jarvis Cell Autonomous, Voice-First & Free-Model Based

### 4.1 Core Principles of Jarvis Cell
1. **Single lean runtime:** Pure Python 3.11+ (`venv-ai` for `faster-whisper`/audio, stdlib everywhere else) + optional compiled Rust CLI sidecar (`oasis-engineer` compiled with `-j 2 --release`), managed by lightweight `nohup` scripts (`start.sh`/`stop.sh`). No Docker, no supervisord, no Electron/Tauri runtime overhead, no MoviePy.
2. **Hard privacy & safety boundary:**
   - **Never auto-approve:** All external side effects (`post_public`, `spend_money`, `send_message`, `use_login`, mutating system fixes) halt into `approvals/pending/*.json` until manually moved to `approvals/approved/`.
   - **Kill switch everywhere:** Single `.jarvis-STOP` file checked at the top of every daemon cycle, scheduled job, API request, and clipper run.
   - **PII scrubber + sovereign data fence:** Port `oasis-core`'s compiled regex PII redaction (`<home>`, `<ip>`, `<mac>`, `<user>`, `<host>`, secret key redaction) in Python (`jarvis/privacy.py`). Never send private docs, credentials, `The Chest`, or raw system secrets to cloud LLMs — only transcripts, public topics, and sanitized queries.

### 4.2 Free-Model Cascade & Crostini Network Hardening
Combine `mystic-oasis-core`'s `ComputeRouter` + `mystic-oasis/packages/model-gateway` circuit-breaker logic into `jarvis/brain.py`:
- **Tier 1 (Primary Free Cloud — Fast/Smart):** **Groq** (`openai/gpt-oss-120b` -> `llama-3.3-70b-versatile`) via `GROQ_API_KEY` (`~/.config/jarvis/.env`, `600`).
- **Tier 2 (Secondary Free Cloud — Long Context / Overflow):** **Google Gemini free tier** (`gemini-2.5-flash` for 1M-token wiki synthesis) and **OpenRouter `:free`** models (`deepseek`/`llama`), each with per-provider daily budget counters and circuit-breaker cooldowns in SQLite/JSON.
- **Tier 3 (Offline / Private-Only Fallback):** Deterministic offline degradation (already live in `~/jarvis`) plus optional **on-demand tiny Ollama** (`qwen2.5:1.5b` or `qwen2.5:3b` with short `keep_alive=2m`, never holding 7B–9B models resident).
- **Crostini IPv4 Fix Without `sudo`:** In Python HTTP clients (`jarvis/brain.py` and market/RSS fetchers), force IPv4 address resolution (`socket.AF_INET` override in connection setup) to eliminate Crostini's IPv6 POST body truncation against `api.groq.com` and Cloudflare APIs without requiring `/etc/gai.conf` edits or Node c-ares workarounds.

### 4.3 Voice-First Pipeline (Sub-3s Turn Target on Chromebook CPU)
Replace heavy `large-v3` + `chatterbox-eg` + `EGTTS` with a unified `jarvis/voice.py` loop exposed via CLI (`voice_turn`) and a single loopback FastAPI + WebAudio PWA cockpit (`127.0.0.1:8000`):
1. **Input / Capture:** Browser WebAudio (`MediaRecorder` via PWA push-to-talk or lightweight client VAD) or local `pw-record`/`arecord` when Crostini mic is enabled. Drop paid `pvporcupine` wake-word licensing; use push-to-talk + lightweight local silence/energy VAD.
2. **STT (`faster-whisper`):** Default to **`base`** (142 MB, already cached, ~1.4s on Chromebook CPU) with **`tiny`** (75 MB, cached) fallback; pin `language="en"` or `"ar"` when user selects mode to prevent Whisper short-clip misdetection. Never load `large-v3` on the interactive path.
3. **Voice-First Brain Prompt:** Enforce concise 1–3 sentence spoken answers, no markdown formatting, Egyptian colloquial Arabic (`المصري`) for Arabic speech, and tool-context injection (clips status, second-brain facts, paper portfolio, system health) BEFORE calling the LLM.
4. **TTS (Two-Tier Free Output):**
   - **Offline Default:** `piper-tts` (`en_US-amy-medium`, `en_GB-alba-medium`, `ar_JO-kareem-medium`, ~63 MB/voice, resolved relative to `sys.executable` to avoid `/usr/bin/piper`). Fast CPU synthesis (<1s), near-zero idle RAM.
   - **Online Expressive ($0):** `edge-tts` (`ar-EG-SalmaNeural` / `ar-EG-ShakirNeural` for Egyptian Arabic, plus UK/US/IE accents) when internet is available, retiring `chatterbox-eg` (5 GB) and `EGTTS` (3–7 GB).

### 4.4 Autonomous Loop & Second Brain Memory
- **Unified Memory (`jarvis/memory.py`):** Merge `my-second-brain`'s Karpathy LLM Wiki (`raw/` immutable sources + `wiki/` markdown + `wiki/index.md` + `wiki/log.md`) with `mystic-oasis`'s `memory-bitemporal.js` (`facts.jsonl` with `valid_from`, `valid_to`, `volatility`, and freshness decay) indexed by **SQLite FTS5** (built into Python `sqlite3`, 0 MB extra dependencies, no ChromaDB, no `basic-memory` daemon, no `nomic-embed-text` RAM hog).
- **Self-Limiting Scheduler (`jarvis/scheduler.py` + AVO Supervisor):** Add `supervisor.py` (ported from `mystic-oasis/code/supervisor.js`) to inspect `logs/scheduler.log` / `logs/actions.jsonl`, detect identical repeated failures or stagnant runs, pause wasteful cloud/local calls automatically, and re-probe periodically.

### 4.5 Unified Media Studio (`jarvis/clipper.py` + `gta6-pipeline`)
- Keep all video rendering local at **`720x1280` 30 fps `libx264 -preset veryfast -crf 23 -pix_fmt yuv420p`** via direct `ffmpeg` (drop MoviePy and 60 fps `1080x1920`).
- Port `gta6-pipeline`'s RSS topic scraper (`scrape_trends.py`), word-level `.ass` karaoke subtitle generator (`auto_studio.py`), synthwave background audio mixing, weekly compilation builder (`compile_weekly.py`), and publishing metadata pack (`prep_publishing.py`), replacing local Ollama scripting with `jarvis/brain.py` (Groq).
- Keep Kaggle Wan 2.1 notebooks as optional manual cloud drops into `~/jarvis-clips/inbox`; keep all publishing behind `approvals/pending/`.

---

## 5. Recommended Port Order (Migration Sequence into Jarvis Cell)

Build sequentially from the existing `~/jarvis` baseline, verifying each stage offline and online before advancing:

| Order | Target Module(s) in Jarvis Cell | Source Repo(s) | What Gets Ported | Why This Order |
|---|---|---|---|---|
| **0 (Done)** | `jarvis/{config,brain,clipper,watch_clips,scheduler,digest,approvals,paper_trader}.py` | Existing `~/jarvis` | Config, Groq client, Whisper clip cutter, nohup watcher, scheduler, daily digest, manual approval gate, paper trader | Already built and verified on this Chromebook. |
| **1. Safety & Brain Hardening** | `jarvis/guard.py`, `jarvis/privacy.py`, `jarvis/brain.py` | `mystic-oasis` (`guard.js`, `packages/model-gateway`), `mystic-oasis-core` (`lib.rs`, `compute_router.rs`), `my-second-brain` (`ipv6` note) | `.jarvis-STOP` global kill switch; append-only `logs/actions.jsonl` (`origin`/`actor`); regex PII scrubber; Python IPv4 socket fix for Crostini Groq POST truncation; circuit breaker + Gemini/OpenRouter `:free` secondary tiers | Eliminates silent network drops, secrets/PII leaks, and runaway loops before adding autonomy or voice. |
| **2. Voice-First Loop & Loopback Cockpit** | `jarvis/voice.py`, `jarvis/server.py`, `web/` (compiled static PWA) | `mystic-oasis` (`app.py`, `stt_engine.py`, `tts_engine.py`, `web/`), `mystic-oasis-core` (`voice/`) | Unified `voice_turn` pipeline (`faster-whisper base/tiny` + `piper-tts` offline + `edge-tts` $0 EN/AR-EG online) + single loopback FastAPI (`127.0.0.1:8000`) serving static built PWA with constant-time token auth | Delivers immediate voice-first interaction within <500 MB RAM and zero Vite/Chatterbox bloat. |
| **3. Second Brain & Bitemporal Memory** | `jarvis/memory.py`, `memory/` (`raw/`, `wiki/`, `facts.jsonl`) | `my-second-brain` (`CLAUDE.md`, `wiki/`), `mystic-oasis` (`memory-bitemporal.js`, `hermes.py`) | Karpathy markdown wiki (`raw/` + `wiki/` + `index.md` + `log.md`) + SQLite FTS5 search + append-only bitemporal `facts.jsonl` with freshness modulation + grounded context injection | Gives voice and autonomous jobs persistent, non-hallucinated personal memory without vector DB overhead. |
| **4. AVO Stagnation Supervisor & Self-Diagnostics** | `jarvis/supervisor.py`, `jarvis/selfdebug.py` | `mystic-oasis` (`supervisor.js`, `selfdebug.js`) | Trajectory monitor reading `logs/actions.jsonl` & `scheduler` runs to pause stagnant/failing jobs and summarize errors read-only in daily digests | Makes unattended autonomy self-limiting and token-cheap on free tiers. |
| **5. Media Studio Upgrades** | `jarvis/clipper.py`, `jarvis/studio/` | `gta6-pipeline` (`scrape_trends.py`, `auto_studio.py`, `compile_weekly.py`, `prep_publishing.py`), `mystic-oasis` (`clipper/`) | Word-level `.ass` karaoke subtitles, background music `amix`, RSS topic queue, Groq storyboard generator, weekly compilation stitcher, and approval-gated publishing packs | Reuses existing `~/jarvis-clips` pipeline and `faster-whisper` cache to multiply content output on CPU. |
| **6. System Diagnostics & Encrypted Vault Sidecar** | `jarvis/diagnostics.py` + optional `bin/oasis-engineer` | `mystic-oasis-core` (`oasis-core`, `oasis-exposure`, `vault.rs`, `rules.rs`, `action_gate.rs`) | Schema v1 `scan --json` host health & `/proc/net/tcp` port-exposure checks, EN/AR lessons, optional read-only Developer Mode hardware bridge, and `The Chest` AES-256-GCM/Argon2 secret/note vault (with firmware/partition/boot mutations hard-blocked) | Adds sovereign host visibility and encrypted personal vault without Tauri GUI weight or brick/wipe risk. |
| **7. Paper Trading Hardening** | `jarvis/paper_trader.py` | `mystic-oasis` (`paper-trading.js`, `market-analyst.js`, `trade-advisor.js`) | Position sizing from `riskPerTrade / stopLoss`, daily loss lockout, anti-forward-looking verdict test, and grounded portfolio context for voice queries | Upgrades existing paper bot with mathematically enforced risk controls. |

### Explicitly Excluded / Deferred from Port
- **Do not port to Chromebook runtime:** `chatterbox-eg` (`tts_worker.py`), Coqui `egtts_engine.py`, `faster-whisper large-v3`, `MoviePy` (`video_renderer.py`), local `7B`/`9B` Ollama models, Tauri desktop shells (`jarvis-app/`, `edfu-app/`), `supervisord`, Docker-in-Crostini, `Playwright` social automation / `Dolphin{anty}`, `sentinel/`, `quantum/`, `n8n/`, and BLE/Wi-Fi `p2p_mesh` hardware daemons.

### Consolidated Loopback Port Allocation (Network Sockets)
- `127.0.0.1:8000` — Unified Jarvis Cell FastAPI + static PWA cockpit (replaces separate `app.py` `:8000`, `serve_memory.py` `:8081`, and `web_hub.py` `:8888`; optional `tailscale serve --https=443` for mobile browser mic).
- `127.0.0.1:11434` — Optional on-demand tiny Ollama (`qwen2.5:1.5b`/`3b`, stopped when idle).
- Retired ports: `:8001` (`tts-worker`), `:8081` (`serve_memory.py`), `:8420` (`sentinel`), `:8888` (`web_hub.py`). Never bind `0.0.0.0` or `::`.

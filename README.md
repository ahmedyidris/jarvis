# Jarvis

[![Jarvis CI](https://img.shields.io/badge/CI-GitHub%20Actions%20(Python%203.11)-blue)](.github/workflows/ci.yml)
[![Stdlib Core](https://img.shields.io/badge/Core-Python%203.11%20Stdlib-green)](requirements.txt)
[![Security Policy](https://img.shields.io/badge/Security-Threat%20Model%20%26%20Audit-informational)](SECURITY.md)

**A local-first, zero-trust, cross-platform autonomous AI assistant and diagnostic/remote-support engine — engineered to run reliably under strict hardware constraints (~3.3 GB available RAM, 0-swap ChromeOS Crostini Linux) with full offline resilience.**

Jarvis decouples untrusted reasoning (cloud LLMs or local fallback) from OS execution via a fail-closed approval gate, SHA-256 hash-chained audit logs, process/memory headroom guards, and zero-dependency stdlib control planes.

---

## Why Jarvis? (Engineering Highlights)

| Metric / Property | Verified Repository Reality |
| :--- | :--- |
| **Automated Verification** | **117+ offline `pytest` tests** (+8 subtests) passing without network access or live API keys |
| **Architecture Decisions** | **41+ Architecture Decision Records (ADRs)** tracked in [DECISIONS.md](DECISIONS.md) |
| **Control & Web Core** | **100% Python stdlib** for daemon, queue, RAG index, circuit breaker, Telegram bot, web dashboard/PWA, diagnostics, self-improvement sandbox, and security audit |
| **Memory Discipline** | Strict `MemAvailable` preflight checks (`900 MB` floor for heavy CPU work, `1536 MB` `RLIMIT_DATA` cap) for 0-swap stability |
| **Continuous Integration** | Offline stdlib test suite, shell syntax checks, and secret-pattern gating in [.github/workflows/ci.yml](.github/workflows/ci.yml) |

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|                        Operator & Remote Control Surfaces                   |
|   CLI Wrappers       Stdlib PWA Dashboard         Telegram Bot (Outbound)   |
|  (./jarvis-*)     (127.0.0.1:8765, jdb_* Auth)   (HTTPS Long-Poll Allowlist)|
+--------+-----------------------+-----------------------------+--------------+
         |                       |                             |
         v                       v                             v
+-----------------------------------------------------------------------------+
|                    Sovereign Execution & Safety Core (Stdlib)               |
|  - Atomic Task Queue (jarvis/queue.py) & Single-Instance Daemon (jarvisd)   |
|  - Fail-Closed Approval Gate (jarvis/approvals.py + jarvis/executors.py)    |
|  - Emergency Kill Switch (~/jarvis/STOP) & MemAvailable Headroom Guard      |
|  - SHA-256 Hash-Chained Audit Log (logs/actions.jsonl) & ./jarvis-sec-audit |
+--------+-----------------------+-----------------------------+--------------+
         |                       |                             |
         v                       v                             v
+--------------------+  +--------------------+  +-----------------------------+
| Brain & Hybrid RAG |  | Diagnostics & Fix  |  | Bilingual Voice & Media     |
| - Gemini -> Groq   |  | - Read-Only Scan   |  | - Auto/Arabic/EN ASR        |
|   -> Offline CB    |  |   (./jarvis-diag)  |  | - Kokoro -> egtts -> Piper  |
| - SQLite + Ollama  |  | - Dry-Run Cleaner  |  |   -> Text Safe Fallback     |
|   RRF / FTS5 Index |  | - Sandbox Propose  |  | - Deterministic Clipper     |
+--------------------+  +--------------------+  +-----------------------------+
```

- **Daemon & Atomic Task Queue**: [jarvis-daemon](jarvis-daemon), [jarvis/queue.py](jarvis/queue.py), and [jarvis/runner.py](jarvis/runner.py) provide single-instance background execution (`data/jarvisd.pid`), sleep/wake checkpoint recovery, deterministic folder listings, and import smoke-tested self-reload.
- **Fail-Closed Approval Gate**: [jarvis/approvals.py](jarvis/approvals.py) and [jarvis/executors.py](jarvis/executors.py) enforce that nothing ever auto-approves, auto-spends, or auto-deletes. High-risk categories (`spend_money`, `send_message`, `use_login`) fail closed with explicit no-executor refusals, while safe `post_public` staging executes at most once idempotently.
- **Per-Provider Circuit Breaker**: [jarvis/brain.py](jarvis/brain.py) tracks per-provider failures, 429 cooldown windows, and daily free-tier call caps in `data/provider_health.json` across `gemini -> groq -> local` offline fallback.
- **Hybrid SQLite + Ollama RAG**: [jarvis/rag.py](jarvis/rag.py) and [jarvis/memory.py](jarvis/memory.py) index wiki Markdown pages, [DECISIONS.md](DECISIONS.md), `facts.jsonl`, and `actions.jsonl` into `data/rag.sqlite` using local Ollama embeddings (`nomic-embed-text`) fused with FTS5 BM25 via Reciprocal Rank Fusion (`k=60`), degrading cleanly to FTS5 when Ollama is offline.
- **Token-Auth Stdlib PWA Dashboard & Telegram Control**: [jarvis/web_dashboard.py](jarvis/web_dashboard.py) serves a mobile-installable PWA (`127.0.0.1:8765` by default) with constant-time Bearer/`X-Jarvis-Token` validation and zero shell endpoints; [jarvis/telegram_bot.py](jarvis/telegram_bot.py) uses outbound HTTPS long-polling with strict `TELEGRAM_CHAT_ID` allowlisting.
- **Bilingual Voice Layer**: [jarvis/voice.py](jarvis/voice.py), [jarvis/asr_groq.py](jarvis/asr_groq.py), and [jarvis/voice_router.py](jarvis/voice_router.py) support configurable/auto-detected English & Arabic speech with graceful fallback (`Kokoro -> egtts -> Piper -> text_only`) when audio hardware or models are absent.
- **Read-Only Diagnostics & Safe Dry-Run Cleaner**: [jarvis/diagnostics.py](jarvis/diagnostics.py) (`./jarvis-diag`, `GET /api/diagnostics`) collects cross-platform Linux/macOS/Windows OS, CPU, RAM/swap, mount, process, sensor, and Jarvis telemetry, plus strictly dry-run byte accounting (`deleted=0`) with symlink protection and system-root refusal.
- **Isolated Self-Improvement Sandbox**: [jarvis/self_improve.py](jarvis/self_improve.py) (`./jarvis-propose`) inspects scrubbed failure logs to draft reviewable proposals under `data/proposals/<id>/`, forbids patches touching `jarvis/approvals.py` or `.env`, and verifies candidate diffs only inside disposable temp directories.
- **Tamper-Evident Audit Log & Self-Audit**: [jarvis/safety.py](jarvis/safety.py) chains new entries in `logs/actions.jsonl` via `prev_hash` and `entry_hash` (SHA-256), verified by [jarvis/security_audit.py](jarvis/security_audit.py) (`./jarvis-sec-audit`) and surfaced as `Security: ok|warn` in `./jarvis-status`.

---

## Quickstart

Run commands from the repository root (`~/jarvis`):

```bash
# 1. Start / check / stop the autonomous daemon
./jarvis-daemon start
./jarvis-daemon status
./jarvis-daemon stop

# 2. Launch / inspect the local token-authenticated PWA dashboard (127.0.0.1:8765)
./jarvis-dashboard start
./jarvis-dashboard status
./jarvis-dashboard stop

# 3. Inspect system hardware, mounts, memory, and cleanable bytes (dry-run only)
./jarvis-diag scan
./jarvis-diag scan --json
./jarvis-diag clean --dry-run

# 4. Run security posture & SHA-256 audit-chain verification
./jarvis-sec-audit
./jarvis-sec-audit --json

# 5. Draft & sandbox-verify bounded self-improvement proposals (never mutates live files)
./jarvis-propose list
./jarvis-propose run --no-llm
./jarvis-propose verify <proposal_id>

# 6. Print overall system, RAG, voice, proposal, security & proof-ladder health
./jarvis-status --no-tests

# 7. Run the full offline test suite
/home/ahmedyidris/venv-ai/bin/python3 -m pytest -v
```

*(Optional cloud keys live exclusively outside the repo in `~/.config/jarvis/.env` at mode `0600` — e.g. `GEMINI_API_KEY=...`, `GROQ_API_KEY=your_groq_api_key_here`, `JARVIS_DASHBOARD_TOKEN=...`. Pause everything anytime with `touch ~/jarvis/STOP`.)*

---

## Key Documentation

- **[SECURITY.md](SECURITY.md)** — Threat model, trust boundaries (`STOP`, fail-closed approvals, isolated sandbox, diagnostics containment, token auth), secret-handling policy, and vulnerability disclosure.
- **[DECISIONS.md](DECISIONS.md)** — Full chronological log of Architecture Decision Records (ADRs) across Stages 1–9.
- **[docs/ROADMAP.md](docs/ROADMAP.md)** — 3-phase trajectory from local sovereign core to cross-platform remote-support agent and multi-tenant SaaS control plane.
- **[docs/PHASE3_SPEC.md](docs/PHASE3_SPEC.md)** — Phase III Multi-Tenant SaaS Control Plane specification (PostgreSQL RLS schema, outbound-only enrollment, dual-control approvals, and REST API contract).

## Stage 9: Portfolio Overview & Credits

- **Verified Baseline (2026-12-16 02:43EET):** `191 passed, 24 subtests passed in 53.29s` on branch `main` at commit `d3bce72`.
- **Local-First Scope:** Runs offline-first with SQLite/JSON persistence, fail-closed approvals, loopback dashboard (`127.0.0.1:8765`), and standard-library-first tooling.
- **Credits:** See [CREDITS.md](CREDITS.md) and [docs/STATE.md](docs/STATE.md).

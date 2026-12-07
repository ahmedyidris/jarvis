# Jarvis Engineering Roadmap

This roadmap traces Jarvis from its completed local-first ChromeOS/Linux sovereign runtime toward packaged cross-platform diagnostics and a multi-tenant enterprise control plane.

Architecture decisions and security invariants underpinning every milestone live in [DECISIONS.md](DECISIONS.md) and [SECURITY.md](SECURITY.md); setup and CLI usage live in [README.md](README.md).

---

## Phase I — Local-First ChromeOS/Linux Sovereign Core (Complete: Stages 1–8)

All Phase I capabilities are implemented, committed on `autonomy-1206`, and backed by offline verification tests:

- **Resilient Runtime & Daemon (`jarvis-daemon`, `jarvis.runner`, `jarvis.queue`)**: Atomic queue persistence, single-instance lockfile, sleep/wake checkpoint recovery, `MemAvailable` preflight floor (`900 MB`) + `RLIMIT_DATA` cap (`1536 MB`) for 0-swap containers, and smoke-tested daemon self-reload.
- **Zero-Trust Action Gate & Outbound Controls (`jarvis.approvals`, `jarvis.executors`, `jarvis.telegram_bot`)**: Fail-closed `approvals/pending/` workflow that never auto-approves, idempotent post-approval execution for `post_public`, explicit refusals for unimplemented high-risk categories (`spend_money`, `send_message`, `use_login`), and allowlisted outbound HTTPS Telegram control.
- **Offline-First Intelligence (`jarvis.brain`, `jarvis.rag`, `jarvis.voice*`)**: Persistent per-provider circuit breaker (`gemini -> groq -> local`), SQLite FTS5 + Ollama embedding RAG with Reciprocal Rank Fusion (`k=60`) and deterministic FTS5 fallback, plus bilingual English/Arabic STT & graceful TTS fallbacks.
- **Lightweight Control, Diagnostics & Self-Audit (`jarvis.web_dashboard`, `jarvis.diagnostics`, `jarvis.self_improve`, `jarvis.security_audit`)**: Token-authenticated stdlib PWA dashboard (`127.0.0.1:8765`), read-only system telemetry + dry-run cleaner (`./jarvis-diag`), isolated proposal/sandbox verification (`./jarvis-propose`), SHA-256 hash-chained `logs/actions.jsonl`, `./jarvis-sec-audit`, and GitHub Actions CI.

---

## Phase II — Cross-Platform Agent Packaging & Remote-Support Workflows (Next)

1. **Multi-OS Agent Distribution (Linux, macOS, Windows, Android)**
   - Package the stdlib core (daemon, diagnostics, dry-run cleaner, approval client, and PWA UI) into reproducible native installers and standalone entrypoints across Linux (`systemd`/user services), macOS (`launchd` + `sysctl`/`vm_stat`), Windows (`GlobalMemoryStatusEx`/SCM), and an Android diagnostic companion.
2. **Remote-Support Diagnostics & Approval-Gated Safe Remediation**
   - Generate signed, secret-scrubbed support bundles from `./jarvis-diag scan --json` + `verify_audit_chain()`.
   - Pair remote diagnostic telemetry with explicitly approved, reversible remediation executors (e.g., confirmed cache cleanup after dry-run preview or service restart workflows gated through `jarvis/approvals.py`).
3. **Hardware-Adaptive Local LLM Routing**
   - Dynamically route inference based on live `scan_system()` memory/CPU/thermal telemetry — dispatching to quantized local models (`Ollama` / `llama.cpp`) when RAM headroom allows, and falling back via the circuit breaker to bounded cloud providers when thermal or memory budgets tighten.

---

## Phase III — Multi-Tenant SaaS Control Plane & Enterprise Platform (Future)

Architecture specification: [`docs/PHASE3_SPEC.md`](PHASE3_SPEC.md) (PostgreSQL Row-Level Security schema, outbound-only Ed25519 enrollment & 15-min JWT/mTLS, dual-control approvals, and Agent/Console REST API contract).

1. **Multi-Tenant Control Plane**
   - Expose fleet-wide status, encrypted heartbeats, and hash-verified audit log aggregation across distributed Jarvis agents behind mutually authenticated mTLS / Tailscale-style private overlays.
2. **Enterprise RBAC & Dual-Control Approvals**
   - Extend single-operator `approvals/pending/` queues to role-based team policies, N-of-M peer sign-off for destructive infrastructure remediations, and immutable compliance exports.
3. **Signed Plugin Marketplace & Custom Domain-Tuned Models**
   - Verify Ed25519/SHA-256 signatures and declarative capability manifests before loading third-party diagnostic analyzers or executors (`jarvis/executors.py`).
   - Support domain-specific diagnostic & customer-support fine-tuned adapters grounded in organization-scoped Hybrid RAG indexes.

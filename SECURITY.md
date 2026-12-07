# Security Policy & Threat Model (`~/jarvis`)

Jarvis is a single-operator, local-first autonomous automation stack designed to run safely on constrained hardware (including 14 GB / 0-swap Linux containers) without silently exposing secrets, shell access, or destructive side effects.

---

## 1. Threat Model

### In-Scope Threats
- **Secret leakage** via LLM prompts, error tracebacks, runner logs, morning reports, improvement proposals, dashboard HTTP responses, or accidental git commits.
- **Unauthorized remote control** over LAN/Tailscale web dashboard requests or inbound Telegram messages.
- **Destructive or unapproved side effects** from LLM hallucinations or prompt-injected workspace content (financial transactions, credential usage, outbound messaging, system-file deletion, or self-modifying live code).
- **Audit log tampering** (silent modification, truncation, or insertion into `logs/actions.jsonl`).
- **Symlink / path-traversal escapes** during agent file operations, cleanup dry-runs, or proposal patch verification.

### Explicit Non-Goals / Out-of-Scope
- Physical root or kernel compromise on the host machine (if an attacker already owns the user account and UID, local files such as `STOP` or private `.env` cannot protect against OS root).
- Multi-tenant isolation across untrusted OS users sharing one account.

---

## 2. Trust Boundaries & Hard Invariants

| Boundary | Enforcement Mechanism | Primary Modules |
| :--- | :--- | :--- |
| **Kill Switch (`STOP`)** | Presence of `~/jarvis/STOP` halts task execution, approval execution, proposal drafting/verification, and cleanup scans immediately. | [jarvis/safety.py](jarvis/safety.py), [jarvis/runner.py](jarvis/runner.py), [jarvis/approvals.py](jarvis/approvals.py), [jarvis/self_improve.py](jarvis/self_improve.py), [jarvis/diagnostics.py](jarvis/diagnostics.py) |
| **Approval Gate (Fail-Closed)** | High-risk / external actions (`spend_money`, `send_message`, `use_login`, `post_public`, outside-workspace writes, unwhitelisted commands) are queued in `approvals/pending/`. Nothing ever auto-approves; `spend_money`, `send_message`, and `use_login` have no auto-executors and report explicit refusal/manual status. Approved executions are idempotent. | [jarvis/approvals.py](jarvis/approvals.py), [jarvis/executors.py](jarvis/executors.py) |
| **Local Daemon & Workspace** | `jarvis-daemon` runs single-instance under `data/jarvisd.pid`, reloads only after an import smoke test passes, and checks `MemAvailable` headroom + `RLIMIT_DATA` caps before heavy workloads. | [jarvis-daemon](jarvis-daemon), [jarvis/runner.py](jarvis/runner.py), [jarvis/safety.py](jarvis/safety.py) |
| **Self-Improvement Sandbox** | `./jarvis-propose` writes reviewable artifacts only under `data/proposals/<id>/`. Diffs targeting `jarvis/approvals.py`, `approvals/`, `.env`, `.git/`, absolute paths, or `..` are rejected. Patch verification runs strictly in a disposable temp copy; live code is never auto-modified or auto-committed. | [jarvis/self_improve.py](jarvis/self_improve.py), [jarvis-propose](jarvis-propose) |
| **Read-Only Diagnostics & Dry-Run Cleaner** | `scan_system()` is strictly read-only. `scan_cleanable_targets()` computes reclaimable bytes in dry-run mode (`deleted=0`), never follows symlinks, refuses system/protected paths (`/`, `/etc`, `/usr`, `/bin`, `~/.ssh`, `approvals/`), and aborts on `STOP`. | [jarvis/diagnostics.py](jarvis/diagnostics.py), [jarvis-diag](jarvis-diag) |
| **Token-Protected Web Dashboard** | Binds to `127.0.0.1:8765` by default (`enabled: false`). All `POST` routes and non-loopback `GET /api/*` routes require constant-time (`hmac.compare_digest`) validation against `JARVIS_DASHBOARD_TOKEN`. Arbitrary shell execution endpoints do not exist. | [jarvis/web_dashboard.py](jarvis/web_dashboard.py), [jarvis-dashboard](jarvis-dashboard) |
| **Telegram Outbound Control** | Uses outbound HTTPS long-polling (`getUpdates` / `sendMessage`) with zero open inbound ports, strict `TELEGRAM_CHAT_ID` allowlisting, strictly typed commands, and token/URL redaction in every log and exception. | [jarvis/telegram_bot.py](jarvis/telegram_bot.py) |

---

## 3. Secret-Handling Policy

1. **Out-of-repo storage**: All credentials (`GEMINI_API_KEY`, `GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `JARVIS_DASHBOARD_TOKEN`) reside exclusively in `~/.config/jarvis/.env` (or process environment), outside the git repository, with POSIX permissions `0600`.
2. **Automatic redaction**: `jarvis.safety.redact_text()` and `jarvis.safety.sanitize_record()` scrub bearer tokens, API key prefixes (`gsk_`, `AIza`, `sk-`, `ghp_`, `jdb_`), Telegram bot URLs/tokens, and sensitive dict keys before writing logs, proposals, diagnostics, dashboard JSON, or morning reports.
3. **Audit-log integrity**: Every entry appended via `jarvis.safety.append_action()` records `prev_hash` and `entry_hash` (`SHA-256` over canonical JSON excluding `entry_hash`), preserving compatibility with leading legacy lines while catching post-chain tampering, deletions, and unhashed injections via `verify_audit_chain()`.
4. **Automated self-audit**: Run `./jarvis-sec-audit` (or `./jarvis-sec-audit --json`) anytime to verify `.env` permissions, `STOP` readability, dashboard auth posture, clean tracked config/docs, and `actions.jsonl` hash-chain integrity. `./jarvis-status` surfaces `Security: ok|warn` cleanly without exposing credentials.

---

## 4. Reporting a Vulnerability

- **Do not** open a public GitHub issue containing live API keys, tokens, `.env` contents, or unredacted private logs.
- Rotate any potentially exposed secret immediately (`GEMINI_API_KEY`, `GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN`, `JARVIS_DASHBOARD_TOKEN`) and touch `~/jarvis/STOP` if autonomous execution should pause during triage.
- Report suspected vulnerabilities privately to the repository maintainer via GitHub Private Vulnerability Reporting (or direct private contact), including reproduction steps, affected module/commit, and expected vs. actual behavior.
- Fixes will be verified against offline regression tests in `tests/` and tracked in `DECISIONS.md`.

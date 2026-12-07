# Jarvis Phase III Architecture Specification — Multi-Tenant SaaS Control Plane

Status: **Draft Specification** (Companion to [docs/ROADMAP.md](ROADMAP.md), [SECURITY.md](../SECURITY.md), and [DECISIONS.md](../DECISIONS.md))

This document specifies the Phase III multi-tenant control plane extending Jarvis's local-first, zero-trust Phase I/II runtime into an enterprise fleet management architecture without compromising host sovereignty.

---

## 1. Overview & Security Invariants

Phase III introduces a shared multi-tenant control plane ("Console Plane") and authenticated outbound telemetry/command channel ("Agent Plane") while preserving every hard boundary documented in [SECURITY.md](../SECURITY.md):

1. **Outbound-Only Agent Connectivity (Zero Open Inbound Ports):**
   - Enrolled Jarvis nodes initiate all control-plane HTTP requests outbound over TLS 1.3 (`HTTPS` / optional `mTLS`).
   - Agents never expose remote control listeners on public or LAN interfaces for SaaS orchestration, extending the Phase I outbound-only model (`jarvis/telegram_bot.py`) to distributed fleets.
2. **Local `~/jarvis/STOP` Kill-Switch Supremacy:**
   - The host-local kill-switch file (`~/jarvis/STOP` or configured `stop_file`) overrides **every** remote control-plane instruction.
   - When `STOP` exists on disk, the agent immediately refuses remote diagnostic triggers, remediation approvals execution, bundle uploads, and enrollment mutations (`KillSwitchActiveError`), reporting `stop_active: true` in its bounded heartbeat.
   - The SaaS control plane has **no API endpoint or mechanism** to delete or bypass a host's local `STOP` file.
3. **Fail-Closed Dual-Control Approvals (`jarvis/approvals.py` Parity):**
   - High-risk and mutating operations (`clean_safe_targets`, service remediation, `post_public`, `spend_money`, `send_message`, `use_login`) remain fail-closed.
   - Nothing ever auto-approves in either the SaaS console or the agent.
   - Remote actions require **dual-control RBAC separation**: an operator (`l1_tech`) requests an approval item, a distinct administrator (`l2_admin`, `approved_by != requested_by`) approves it in the control plane, and the sovereign local agent still enforces local whitelist validation, `~/jarvis/STOP` checks, path containment, and idempotent single-execution before mutating anything locally.
4. **Tamper-Evident SHA-256 Hash-Chained Audit Sync:**
   - Agents maintain an append-only local SHA-256 hash chain (`logs/actions.jsonl` using `prev_hash` and `entry_hash` via `jarvis/safety.py`) and sync batches idempotently to `audit_events`.
   - Every payload and diagnostic bundle continues to pass through `jarvis.safety.sanitize_record()` on the host before leaving disk; `.env` files, private keys, and raw secrets never leave the agent.

```text
+-------------------------------------------------------------------+
| Sovereign Host Node (Linux / macOS / Windows)                     |
|                                                                   |
|  ~/.config/jarvis/          ~/jarvis/STOP (local supreme override)|
|   |- .env (0600)             |- jarvisd / jarvis/approvals.py     |
|   |- agent.ed25519.key (0600)|- jarvis/safety.py (SHA-256 chain)  |
|                              |- jarvis/diagnostics.py (bundle)    |
+------------------------------+------------------------------------+
                               | Outbound-only HTTPS / mTLS
                               | (0 inbound ports on agent)
                               v
+-------------------------------------------------------------------+
| Phase III Control Plane                                           |
|  - Agent Plane API (/v1/agents/*): JWT (15m) or mTLS              |
|  - Console Plane API (/v1/*): OIDC + RBAC (viewer/l1_tech/l2_admin)
|  - PgBouncer (transaction pool) -> per-tx set_config(...)         |
|  - PostgreSQL (FORCE ROW LEVEL SECURITY, non-owner jarvis_api role)|
+-------------------------------------------------------------------+
```

---

## 2. Core Database Schema (PostgreSQL + Row-Level Security)

Phase III uses a shared PostgreSQL cluster with strict defense-in-depth tenant isolation:

- **Mandatory RLS on all tenant-scoped tables:** Every tenant-owned table enables both `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY`.
- **Non-owner API role without `BYPASSRLS`:** Application connections use a dedicated least-privilege role (`jarvis_api`) that is **not** a superuser, has **`NOBYPASSRLS`**, and does **not** own the tables (preventing accidental RLS bypass by table ownership).
- **PgBouncer Transaction Pooling Safety:** Every request transaction sets tenant scope transaction-locally at transaction start:
  ```sql
  SELECT set_config('app.current_tenant', $1::text, true);
  ```
  Because `is_local = true`, PostgreSQL automatically clears `app.current_tenant` at `COMMIT`/`ROLLBACK` before PgBouncer returns the server connection to the transaction pool.
- **Fail-Closed Policy Evaluation:** Policies use `NULLIF(current_setting('app.current_tenant', true), '')::uuid`, returning zero rows if `app.current_tenant` is unset or empty.

### 2.1 Database Role & RLS Helper Setup

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Least-privilege runtime role: never table owner, never BYPASSRLS
-- CREATE ROLE jarvis_api LOGIN PASSWORD '...' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;

CREATE TABLE tenants (
    tenant_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug         TEXT NOT NULL UNIQUE CHECK (slug ~ '^[a-z0-9][a-z0-9-]{1,62}$'),
    display_name TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE users (
    user_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id    UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    oidc_subject TEXT NOT NULL,
    email        TEXT NOT NULL,
    role         TEXT NOT NULL CHECK (role IN ('viewer', 'l1_tech', 'l2_admin')),
    disabled_at  TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, oidc_subject),
    UNIQUE (tenant_id, email),
    UNIQUE (tenant_id, user_id)
);

CREATE TABLE enrollment_tokens (
    token_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id    UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    token_hash   TEXT NOT NULL UNIQUE CHECK (token_hash ~ '^[0-9a-f]{64}$'),
    label        TEXT NOT NULL DEFAULT '',
    created_by   UUID NOT NULL,
    expires_at   TIMESTAMPTZ NOT NULL,
    used_at      TIMESTAMPTZ,
    revoked_at   TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, created_by) REFERENCES users(tenant_id, user_id),
    CHECK (expires_at > created_at)
);

CREATE TABLE agents (
    agent_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id         UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    hostname          TEXT NOT NULL,
    os_name           TEXT NOT NULL,
    os_arch           TEXT NOT NULL,
    jarvis_version    TEXT NOT NULL,
    public_key_ed25519 TEXT NOT NULL,
    key_fingerprint   TEXT NOT NULL CHECK (key_fingerprint ~ '^[0-9a-f]{64}$'),
    stop_active       BOOLEAN NOT NULL DEFAULT false,
    status            TEXT NOT NULL DEFAULT 'enrolled' CHECK (status IN ('enrolled', 'degraded', 'stopped', 'revoked')),
    last_seen_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_heartbeat    JSONB NOT NULL DEFAULT '{}'::jsonb,
    enrolled_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, key_fingerprint),
    UNIQUE (tenant_id, agent_id)
);

CREATE TABLE diagnostic_bundles (
    bundle_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id            UUID NOT NULL,
    agent_id             UUID NOT NULL,
    schema_version       TEXT NOT NULL,
    sha256               TEXT NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    size_bytes           BIGINT NOT NULL CHECK (size_bytes >= 0),
    object_key           TEXT NOT NULL,
    manifest_json        JSONB NOT NULL,
    redacted             BOOLEAN NOT NULL DEFAULT true CHECK (redacted = true),
    uploaded_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, agent_id) REFERENCES agents(tenant_id, agent_id) ON DELETE CASCADE
);

CREATE TABLE approval_requests (
    req_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id         UUID NOT NULL,
    agent_id          UUID NOT NULL,
    action_type       TEXT NOT NULL CHECK (action_type IN ('clean_safe_targets', 'post_public', 'spend_money', 'send_message', 'use_login')),
    summary           TEXT NOT NULL,
    payload_json      JSONB NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'executed', 'failed', 'expired')),
    requested_by      UUID NOT NULL,
    approved_by       UUID,
    agent_result_json JSONB,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved_at       TIMESTAMPTZ,
    executed_at       TIMESTAMPTZ,
    FOREIGN KEY (tenant_id, agent_id) REFERENCES agents(tenant_id, agent_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, requested_by) REFERENCES users(tenant_id, user_id),
    FOREIGN KEY (tenant_id, approved_by) REFERENCES users(tenant_id, user_id),
    -- Dual-control: approver must be a distinct user from requester
    CHECK (approved_by IS NULL OR approved_by <> requested_by),
    UNIQUE (tenant_id, req_id)
);

CREATE TABLE audit_events (
    event_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     UUID NOT NULL,
    agent_id      UUID NOT NULL,
    seq_no        BIGINT NOT NULL CHECK (seq_no >= 0),
    timestamp_utc TIMESTAMPTZ NOT NULL,
    origin        TEXT NOT NULL,
    actor         TEXT NOT NULL,
    action_type   TEXT NOT NULL,
    status        TEXT NOT NULL,
    prev_hash     TEXT NOT NULL CHECK (prev_hash ~ '^[0-9a-f]{64}$'),
    entry_hash    TEXT NOT NULL CHECK (entry_hash ~ '^[0-9a-f]{64}$'),
    payload_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
    synced_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, agent_id) REFERENCES agents(tenant_id, agent_id) ON DELETE CASCADE,
    UNIQUE (tenant_id, agent_id, seq_no),
    UNIQUE (tenant_id, agent_id, entry_hash)
);

-- Enable & force strict RLS on every tenant-scoped table
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE users FORCE ROW LEVEL SECURITY;
ALTER TABLE enrollment_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE enrollment_tokens FORCE ROW LEVEL SECURITY;
ALTER TABLE agents ENABLE ROW LEVEL SECURITY;
ALTER TABLE agents FORCE ROW LEVEL SECURITY;
ALTER TABLE diagnostic_bundles ENABLE ROW LEVEL SECURITY;
ALTER TABLE diagnostic_bundles FORCE ROW LEVEL SECURITY;
ALTER TABLE approval_requests ENABLE ROW LEVEL SECURITY;
ALTER TABLE approval_requests FORCE ROW LEVEL SECURITY;
ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_events FORCE ROW LEVEL SECURITY;

-- Consistent fail-closed tenant isolation policy applied to all 6 tenant-scoped tables
CREATE POLICY tenant_isolation_users ON users
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);

CREATE POLICY tenant_isolation_enrollment_tokens ON enrollment_tokens
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);

CREATE POLICY tenant_isolation_agents ON agents
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);

CREATE POLICY tenant_isolation_diagnostic_bundles ON diagnostic_bundles
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);

CREATE POLICY tenant_isolation_approval_requests ON approval_requests
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);

CREATE POLICY tenant_isolation_audit_events ON audit_events
    USING (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant', true), '')::uuid);
```

---

## 3. Outbound Agent Enrollment Flow

Agent onboarding requires zero open ports on the edge device and zero long-lived static shared secrets on the server:

1. **Bootstrap Token Minting (`l2_admin`):**
   - An `l2_admin` authenticates via OIDC and calls `POST /v1/enrollment-tokens` with optional expiry (capped at **15 minutes**, single-use).
   - The server generates a CSPRNG bootstrap token, stores **only** `SHA-256(token)` in `enrollment_tokens.token_hash`, and returns the plaintext token once to the administrator.
2. **Local Keypair Generation (`jarvis enroll`):**
   - On the target host, the operator invokes `jarvis enroll --control-plane https://control.example/v1` (passing the bootstrap token via stdin or environment without writing it into git/repo config).
   - Agent first checks `~/jarvis/STOP`; if present, `jarvis enroll` aborts immediately.
   - Agent generates an **Ed25519 keypair** in `~/.config/jarvis/` (e.g., `~/.config/jarvis/agent.ed25519.key`) with strict **`0600`** permissions (`0o600` on POSIX, equivalent ACL on Windows). The private key never leaves the host.
3. **Outbound Enrollment Exchange (`POST /v1/agents/enroll`):**
   - Agent sends `{bootstrap_token, public_key_ed25519, key_fingerprint, hostname, os_name, os_arch, jarvis_version}`.
   - Inside an RLS/bootstrap lookup transaction, the control plane atomically consumes the token (`WHERE token_hash = sha256(bootstrap_token) AND used_at IS NULL AND revoked_at IS NULL AND expires_at > now()`) setting `used_at = now()`.
   - Control plane inserts the `agents` row and returns `agent_id`, `tenant_id`, heartbeat interval, and either:
     - a **short-lived JWT (`15m` TTL)** bound to `(tenant_id, agent_id, key_fingerprint)`, or
     - an **mTLS client certificate** signed by the tenant CA bound to the agent's public key.
4. **Nonce-Signed JWT Refresh (`POST /v1/agents/token/refresh`):**
   - Before the 15-minute JWT expires, the agent sends `{agent_id, nonce, issued_at, signature}` where `signature = Ed25519.Sign(private_key, f"{agent_id}:{nonce}:{issued_at}")`.
   - Control plane validates timestamp skew (`<= 60s`), checks `nonce` uniqueness (replay cache TTL >= 120s), verifies the signature against `agents.public_key_ed25519`, checks `agents.status != 'revoked'`, and mints a fresh 15-minute JWT.
5. **Bounded Heartbeat Polling (`POST /v1/agents/heartbeat`):**
   - Agent polls outbound on a bounded interval (default 60s + jitter, capped exponential backoff offline, memory-guarded under `~/jarvis/STOP`).
   - Heartbeat payload reports sanitized health metrics (`ram_available_mb`, `stop_active`, `audit_head_hash`, `router_decision`) and receives pending read-only `commands/diag` jobs or `l2_admin`-approved `approval_requests` awaiting local policy check & execution.

```text
Admin (l2_admin)             Control Plane                 Local Agent (jarvis enroll)
      |                            |                                   |
      |-- POST /v1/enrollment-tokens ->| (stores sha256(tok), 15m TTL) |
      |<-- bootstrap_token --------|                                   |
      |                                                                |
      |   (out-of-band paste / env to host CLI) ---------------------->|
      |                                                                |-- check STOP clear
      |                                                                |-- gen Ed25519 (0600)
      |                                 <-- POST /v1/agents/enroll ----|
      |                                 | (atomic single-use consume)  |
      |                                 |-- 15m JWT or mTLS + config ->|
      |                                                                |
      |                                 <-- POST /v1/agents/token/refresh (Ed25519 nonce sig)
      |                                 <-- POST /v1/agents/heartbeat (bounded poll)
```

---

## 4. REST API Contract

All timestamps are UTC RFC 3339 / ISO 8601 (`+00:00` or `Z`). All endpoints enforce TLS and reject payloads containing unredacted local credentials where applicable.

### 4.1 Agent Plane (Outbound-Only From Enrolled Agent)

Authentication: Agent Bearer JWT (`15m` TTL) or mTLS client certificate (`POST /v1/agents/enroll` authenticates with the single-use bootstrap token; `POST /v1/agents/token/refresh` authenticates with the agent's Ed25519 nonce signature). Server extracts `(tenant_id, agent_id)` from the verified credential and executes `set_config('app.current_tenant', tenant_id, true)`.

| Endpoint | Purpose | Request Payload | Response & Invariants |
| :--- | :--- | :--- | :--- |
| `POST /v1/agents/enroll` | Exchange single-use 15-min bootstrap token & Ed25519 public key for agent identity | `{bootstrap_token, public_key_ed25519, key_fingerprint, hostname, os_name, os_arch, jarvis_version}` | `201 Created`: `{agent_id, tenant_id, auth_mode, access_token, expires_in_sec: 900, heartbeat_interval_sec}`. Rejects expired/used/revoked tokens (`401`). |
| `POST /v1/agents/token/refresh` | Renew short-lived 15-min agent JWT using Ed25519 nonce signature | `{agent_id, nonce, issued_at, signature}` | `200 OK`: `{access_token, expires_in_sec: 900}`. Rejects replayed nonces, invalid signatures, or revoked agents (`401`). |
| `POST /v1/agents/heartbeat` | Report host runtime state (`stop_active`, RAM, audit head) and fetch queued tasks | `{stop_active, jarvis_version, ram_available_mb, audit_head_hash, audit_seq_no, router_summary}` | `200 OK`: `{server_time, diag_commands: [...], approved_actions: [...]}`. When `stop_active=true`, dispatches empty work lists and marks status `stopped`. |
| `POST /v1/agents/{id}/bundles` | Upload secret-redacted diagnostic ZIP exported by `jarvis-diag bundle` | Multipart or presigned metadata `{schema_version, sha256, size_bytes, manifest_json}` + sanitized `.zip` | `201 Created`: `{bundle_id, sha256, verified: true}`. Server recomputes archive SHA-256 and parses `manifest.json`; aborts upload on host if `STOP` is active. |
| `POST /v1/agents/{id}/audit-sync` | Append batches of hash-chained `logs/actions.jsonl` entries idempotently | `{entries: [{seq_no, timestamp_utc, origin, actor, action_type, status, prev_hash, entry_hash, payload}]}` | `200 OK`: `{accepted_count, highest_seq_no, head_hash}`. Rejects broken `prev_hash` linkage (`409 Conflict`). |
| `POST /v1/agents/{id}/approvals/{req_id}/result` | Report local policy check & idempotent execution result for an approved action | `{status: "executed" \| "failed" \| "refused_stop", result_json, audit_entry_hash}` | `200 OK`: `{req_id, recorded_status}`. Never re-executes or overrides `refused_stop`. |

### 4.2 Console Plane (OIDC + RBAC)

Authentication: OIDC ID/access token verified against tenant issuer; RBAC role loaded from tenant-scoped `users` table (`viewer` < `l1_tech` < `l2_admin`), with `set_config('app.current_tenant', tenant_id, true)` applied per transaction.

| Endpoint | Min Role | Purpose | Request / Validation | Response |
| :--- | :--- | :--- | :--- | :--- |
| `POST /v1/enrollment-tokens` | `l2_admin` | Mint a single-use 15-min bootstrap enrollment token | `{label, ttl_sec? <= 900}` | `201 Created`: `{token_id, bootstrap_token, expires_at}` (token shown once, only `token_hash` persisted). |
| `GET /v1/agents` | `viewer` | List tenant agents, online/heartbeat health, and `stop_active` state | Query filters: `?status=enrolled\|stopped\|degraded` | `200 OK`: `{agents: [{agent_id, hostname, os_name, os_arch, status, stop_active, last_seen_at}]}`. |
| `POST /v1/agents/{id}/commands/diag` | `l1_tech` | Queue a read-only `diag scan` or `diag bundle` request for next heartbeat | `{mode: "scan" \| "bundle", include_clean_dry_run: true}` (mutating actions forbidden here) | `202 Accepted`: `{command_id, agent_id, status: "queued"}`. Agent still aborts if `STOP` active. |
| `POST /v1/approvals` | `l1_tech` | Propose a high-risk/mutating approval item (e.g., `clean_safe_targets`) | `{agent_id, action_type, summary, payload_json}` (status fixed to `pending`) | `201 Created`: `{req_id, status: "pending", requested_by}`. Cannot self-approve. |
| `POST /v1/approvals/{req_id}/approve` | `l2_admin` | Grant human dual-control sign-off on a pending approval item | `{decision: "approve" \| "reject", comment?}`. Enforces `approved_by <> requested_by` and `status == 'pending'`. | `200 OK`: `{req_id, status: "approved" \| "rejected", approved_by, approved_at}`. |
| `GET /v1/audit-events/verify` | `viewer` | Verify tamper-evident SHA-256 hash-chain continuity for an agent/tenant window | Query params: `?agent_id=<uuid>&from_seq=0` | `200 OK`: `{ok: true \| false, status: "verified" \| "tampered", checked_events, head_hash, failures: [...]}`. |

---

## 5. Implementation Phasing & Compatibility Guarantees

- **Zero Breaking Changes to Local Sovereign Mode:** Phase I/II standalone operators continue running completely offline without configuring any Phase III control plane URL or enrollment credentials.
- **No Secret Leakage:** `jarvis.security_audit` checks keep repo docs and tracked configuration clean across all CI workflows, and remote diagnostic bundles reuse the Phase II redacted ZIP format (`manifest.json` + SHA-256 verification).
- **Approval Gate Integrity:** Remote `POST /v1/approvals/{req_id}/approve` only marks control-plane sign-off; the local `jarvis/approvals.py` gate, executor registry, and `~/jarvis/STOP` check remain authoritative on every host.

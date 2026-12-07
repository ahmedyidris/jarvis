"""Phase III Step 3: Leased task execution, heartbeat renewal, release, and result reporting.

Uses Python standard library only. Enforces `~/jarvis/STOP` supremacy, requires a local
enrolled agent identity via `resolve_enroll_paths()`, derives deterministic idempotency
keys for retry-safe execution/reporting, honors `jarvis/approvals.py` fail-closed gates,
and strictly redacts tokens and private keys across all state, logs, and outputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

from jarvis import __version__
from jarvis.approvals import ALLOWED_ACTION_TYPES, find_approved_request, list_requests, require_or_queue
from jarvis.config import get_path, load_config
from jarvis.diagnostics import export_diagnostic_bundle, scan_system
from jarvis.enroll import _atomic_write_json, _scrub_secrets, resolve_enroll_paths
from jarvis.executors import UNIMPLEMENTED_ACTION_TYPES, execute_approved_request
from jarvis.heartbeat import (
    DEFAULT_HEARTBEAT_TIMEOUT_S,
    _load_enrolled_context,
    _read_audit_head,
    _resolve_session_token,
    _signed_post,
    poll_lease,
)
from jarvis.safety import append_action, file_lock, get_stop_file, is_stopped, redact_text, verify_audit_chain

LEASE_STATE_FILENAME = "lease_state.json"
DEFAULT_LEASE_TIMEOUT_S = DEFAULT_HEARTBEAT_TIMEOUT_S
DEFAULT_LEASE_EXTEND_S = 300
MAX_TRACKED_LEASES = 200
_SAFE_LEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_READ_ONLY_DIAG_MODES = frozenset({"scan", "diag_scan"})
_BUNDLE_DIAG_MODES = frozenset({"bundle", "diag_bundle"})
_AUDIT_MODES = frozenset({"audit_verify", "verify_audit_chain"})
_TERMINAL_EXEC_STATUSES = frozenset({"completed", "refused_approval", "refused_unsupported"})


def _clean_lease_id(lease_id: str | None) -> str:
    clean = str(lease_id or "").strip()
    if not clean or ".." in clean or not _SAFE_LEASE_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid or unsafe lease_id: {redact_text(str(lease_id or ''), preserve_home=True)!r}")
    return clean


def _normalize_attempt(attempt: Any) -> int:
    try:
        val = int(attempt if attempt is not None else 1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid lease attempt value: {attempt!r}") from exc
    if val < 1:
        raise ValueError(f"Lease attempt must be >= 1, got {val}")
    return val


def derive_idempotency_key(
    agent_id: str,
    lease_id: str,
    *,
    attempt: int = 1,
    operation: str = "execute",
    scope: str = "step3",
) -> str:
    """Derive a deterministic SHA-256 idempotency key for lease execution or HTTP calls."""
    clean_agent = str(agent_id or "").strip()
    if not clean_agent:
        raise ValueError("agent_id is required to derive an idempotency key")
    clean_lease = _clean_lease_id(lease_id)
    attempt_num = _normalize_attempt(attempt)
    op_clean = str(operation or "execute").strip().lower() or "execute"
    scope_clean = str(scope or "step3").strip().lower() or "step3"
    material = f"jarvis.lease.{scope_clean}.v1|{clean_agent}|{clean_lease}|{attempt_num}|{op_clean}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"idem_{digest[:32]}"


def resolve_lease_state_path(
    cfg: dict[str, Any] | None = None,
    *,
    state_dir: str | Path | None = None,
) -> Path:
    """Resolve portable local ledger path alongside agent_identity.json."""
    paths = resolve_enroll_paths(cfg, state_dir=state_dir)
    return paths["state_dir"] / LEASE_STATE_FILENAME


def _load_lease_ledger(ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.is_file():
        return {"schema_version": "jarvis.lease_state.v1", "leases": {}}
    try:
        raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("leases"), dict):
            return {
                "schema_version": str(raw.get("schema_version") or "jarvis.lease_state.v1"),
                "leases": dict(raw["leases"]),
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema_version": "jarvis.lease_state.v1", "leases": {}}


def _save_lease_ledger(
    ledger_path: Path,
    ledger: dict[str, Any],
    *,
    secret_literals: tuple[str, ...] = (),
) -> None:
    leases = ledger.get("leases") if isinstance(ledger.get("leases"), dict) else {}
    if len(leases) > MAX_TRACKED_LEASES:
        ordered = sorted(
            leases.items(),
            key=lambda kv: str((kv[1] or {}).get("updated_at") or ""),
        )
        leases = dict(ordered[-MAX_TRACKED_LEASES:])
        ledger["leases"] = leases
    sanitized = _scrub_secrets(ledger, secret_literals)
    _atomic_write_json(ledger_path, sanitized, secret_mode=False)


def _token_secrets(token: str | None, token_env: str | None) -> tuple[str, ...]:
    resolved = _resolve_session_token(token, token_env) or ""
    return tuple(dict.fromkeys(s for s in (token or "", resolved) if s))


def _update_ledger_entry(
    ledger_path: Path,
    lease_id: str,
    updates: dict[str, Any],
    *,
    preserve_if_truthy: tuple[str, ...] = (),
    secret_literals: tuple[str, ...] = (),
) -> None:
    with file_lock(ledger_path):
        ledger = _load_lease_ledger(ledger_path)
        entry = dict(ledger["leases"].get(lease_id) or {})
        merged = dict(updates)
        for key in preserve_if_truthy:
            if entry.get(key) and not merged.get(key):
                merged[key] = entry[key]
        entry.update(merged)
        ledger["leases"][lease_id] = entry
        _save_lease_ledger(ledger_path, ledger, secret_literals=secret_literals)


def _stopped_response(cfg: dict[str, Any], operation: str, secret_literals: tuple[str, ...] = ()) -> dict[str, Any]:
    stop_path = redact_text(str(get_stop_file(cfg)), preserve_home=True)
    return _scrub_secrets(
        {
            "ok": False,
            "status": "stopped",
            "stop_active": True,
            "operation": operation,
            "error": f"Kill switch active ({stop_path}); refusing {operation}.",
        },
        secret_literals,
    )


def _preflight_enrolled(
    cfg: dict[str, Any],
    *,
    operation: str,
    state_dir: str | Path | None = None,
    endpoint: str | None = None,
    secret_literals: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]] | dict[str, Any]:
    if is_stopped(cfg):
        return _stopped_response(cfg, operation, secret_literals)

    loaded = _load_enrolled_context(cfg, state_dir=state_dir, endpoint_override=endpoint)
    if isinstance(loaded, dict):
        loaded["operation"] = operation
        return _scrub_secrets(loaded, secret_literals)
    return loaded


def _lease_post_with_state(
    *,
    operation: str,
    lease_id: str,
    action_name: str,
    payload: dict[str, Any],
    attempt: int = 1,
    idempotency_key: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    config = cfg or load_config()
    session_token = _resolve_session_token(token, token_env)
    secret_literals = tuple(s for s in (token or "", session_token or "") if s)
    pre = _preflight_enrolled(
        config,
        operation=operation,
        state_dir=state_dir,
        endpoint=endpoint,
        secret_literals=secret_literals,
    )
    if isinstance(pre, dict):
        return pre
    state_data, material, paths = pre
    all_secrets = tuple(s for s in (*secret_literals, str(material.get("private_key_b64") or "")) if s)

    try:
        clean_id = _clean_lease_id(lease_id)
        attempt_num = _normalize_attempt(attempt)
    except ValueError as exc:
        return _scrub_secrets(
            {
                "ok": False,
                "status": "invalid_request",
                "operation": operation,
                "error": str(exc),
            },
            all_secrets,
        )

    idem_key = idempotency_key or derive_idempotency_key(
        str(state_data["agent_id"]),
        clean_id,
        attempt=attempt_num,
        operation=action_name,
    )
    outbound = _scrub_secrets(dict(payload), all_secrets)
    outbound.update(
        {
            "lease_id": clean_id,
            "attempt": attempt_num,
            "idempotency_key": idem_key,
            "stop_active": False,
        }
    )

    res = _signed_post(
        operation=operation,
        action_suffix=f"leases/{clean_id}/{action_name}",
        payload=outbound,
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
        extra_headers={"Idempotency-Key": idem_key},
    )
    res["lease_id"] = clean_id
    res["attempt"] = attempt_num
    res["idempotency_key"] = idem_key
    res["ledger_path"] = str(paths["state_dir"] / LEASE_STATE_FILENAME)
    return _scrub_secrets(res, all_secrets)


def renew_lease(
    lease_id: str,
    *,
    attempt: int = 1,
    extend_seconds: int = DEFAULT_LEASE_EXTEND_S,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extend an active task lease heartbeat via `POST /v1/agents/leases/{lease_id}/renew`."""
    config = cfg or load_config()
    secrets_tuple = _token_secrets(token, token_env)
    ext_s = max(15, int(extend_seconds))
    res = _lease_post_with_state(
        operation="lease_renew",
        lease_id=lease_id,
        action_name="renew",
        payload={"extend_seconds": ext_s},
        attempt=attempt,
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )
    if not res.get("ok") or dry_run:
        return _scrub_secrets(res, secrets_tuple)
    if is_stopped(config):
        return _stopped_response(config, "lease_renew", secrets_tuple)

    sdata = res.pop("server_data", {}) or {}
    res.pop("state_data", None)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger_path = Path(res["ledger_path"])
    _update_ledger_entry(
        ledger_path,
        res["lease_id"],
        {
            "lease_id": res["lease_id"],
            "attempt": res["attempt"],
            "last_renewed_at": now_utc,
            "renew_idempotency_key": res["idempotency_key"],
            "expires_at": sdata.get("expires_at"),
            "updated_at": now_utc,
        },
        preserve_if_truthy=("expires_at",),
        secret_literals=secrets_tuple,
    )

    res.update(
        {
            "status": "renewed",
            "renewed_at": now_utc,
            "extend_seconds": ext_s,
            "expires_at": sdata.get("expires_at"),
        }
    )
    return _scrub_secrets(res, secrets_tuple)


def release_lease(
    lease_id: str,
    *,
    reason: str = "worker_release",
    attempt: int = 1,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Release/abandon a claimed lease cleanly via `POST /v1/agents/leases/{lease_id}/release`."""
    config = cfg or load_config()
    secrets_tuple = _token_secrets(token, token_env)
    clean_reason = str(_scrub_secrets(redact_text(str(reason or "worker_release").strip()[:200], preserve_home=True), secrets_tuple)) or "worker_release"
    res = _lease_post_with_state(
        operation="lease_release",
        lease_id=lease_id,
        action_name="release",
        payload={"reason": clean_reason},
        attempt=attempt,
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )
    if not res.get("ok") or dry_run:
        return _scrub_secrets(res, secrets_tuple)
    if is_stopped(config):
        return _stopped_response(config, "lease_release", secrets_tuple)

    res.pop("server_data", None)
    res.pop("state_data", None)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _update_ledger_entry(
        Path(res["ledger_path"]),
        res["lease_id"],
        {
            "lease_id": res["lease_id"],
            "attempt": res["attempt"],
            "released_at": now_utc,
            "release_reason": clean_reason,
            "release_idempotency_key": res["idempotency_key"],
            "lease_state": "released",
            "updated_at": now_utc,
        },
        secret_literals=secrets_tuple,
    )

    res.update(
        {
            "status": "released",
            "released_at": now_utc,
            "reason": clean_reason,
        }
    )
    return _scrub_secrets(res, secrets_tuple)


def report_lease_result(
    lease_id: str,
    *,
    task_status: str,
    result_payload: dict[str, Any] | None = None,
    attempt: int = 1,
    idempotency_key: str | None = None,
    audit_entry_hash: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Report bounded lease execution results to `POST /v1/agents/leases/{lease_id}/result`."""
    config = cfg or load_config()
    secrets_tuple = _token_secrets(token, token_env)
    norm_status = str(task_status or "").strip() or "failed"
    scrubbed_result = _scrub_secrets(dict(result_payload or {}), secrets_tuple)
    body_payload: dict[str, Any] = {
        "status": norm_status,
        "result_status": norm_status,
        "result": scrubbed_result,
    }
    if audit_entry_hash:
        body_payload["audit_entry_hash"] = str(audit_entry_hash)

    res = _lease_post_with_state(
        operation="lease_result",
        lease_id=lease_id,
        action_name="result",
        payload=body_payload,
        attempt=attempt,
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )
    if dry_run:
        return _scrub_secrets(res, secrets_tuple)
    if is_stopped(config):
        return _stopped_response(config, "lease_result", secrets_tuple)

    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clean_id = res.get("lease_id")
    if clean_id and res.get("ledger_path"):
        ledger_path = Path(res["ledger_path"])
        updates: dict[str, Any] = {
            "lease_id": clean_id,
            "attempt": res.get("attempt", attempt),
            "result_idempotency_key": res.get("idempotency_key"),
            "updated_at": now_utc,
        }
        if res.get("ok"):
            updates.update(
                {
                    "reported": True,
                    "reported_at": now_utc,
                    "reported_status": norm_status,
                    "reported_http_status": res.get("http_status"),
                    "lease_state": "completed_reported",
                }
            )
        else:
            updates.update(
                {
                    "reported": False,
                    "last_report_error": redact_text(str(res.get("error") or ""), preserve_home=True),
                    "last_report_status": res.get("status"),
                    "last_report_http_status": res.get("http_status"),
                }
            )
        _update_ledger_entry(
            ledger_path,
            clean_id,
            updates,
            preserve_if_truthy=("reported",),
            secret_literals=secrets_tuple,
        )

    if not res.get("ok"):
        return _scrub_secrets(res, secrets_tuple)

    sdata = res.pop("server_data", {}) or {}
    res.pop("state_data", None)
    res.update(
        {
            "status": "reported",
            "reported_at": now_utc,
            "recorded_status": sdata.get("recorded_status") or norm_status,
        }
    )
    return _scrub_secrets(res, secrets_tuple)


def _find_approved_for_lease(
    action_type: str,
    approval_id: str,
    cfg: dict[str, Any],
) -> Path | None:
    approved_dir = get_path(cfg, "approvals_approved_dir")
    if approval_id:
        clean_req = approval_id[:-5] if approval_id.endswith(".json") else approval_id
        if "/" in clean_req or "\\" in clean_req or ".." in clean_req:
            return None
        for path, data in list_requests(approved_dir):
            id_match = path.stem == clean_req or str(data.get("id") or "") == clean_req
            type_match = not action_type or str(data.get("action_type") or "") == action_type
            if id_match and type_match and data.get("status") != "executed":
                return path
        # Never substitute a different approved request when an explicit approval_id was requested.
        return None
    if action_type in ALLOWED_ACTION_TYPES:
        return find_approved_request(action_type, cfg=cfg)
    return None


def _run_leased_task_body(
    lease: dict[str, Any],
    *,
    cfg: dict[str, Any],
    clean_id: str,
) -> tuple[bool, str, dict[str, Any]]:
    raw_type = str(
        lease.get("task_type")
        or lease.get("action_type")
        or lease.get("kind")
        or lease.get("mode")
        or ""
    ).strip().lower()
    payload = lease.get("payload") if isinstance(lease.get("payload"), dict) else {}
    if raw_type in ("commands/diag", "diag"):
        raw_type = f"diag_{str(payload.get('mode') or 'scan').strip().lower()}"

    if raw_type in _READ_ONLY_DIAG_MODES:
        report = scan_system(cfg, include_processes=bool(payload.get("include_processes", False)))
        summary = {
            "os": report.get("os"),
            "memory": (report.get("memory") or {}).get("ram"),
            "jarvis": report.get("jarvis"),
            "disks_count": len(report.get("disks") or []),
            "redacted": True,
        }
        return True, "completed", summary

    if raw_type in _BUNDLE_DIAG_MODES:
        bundle_dir = get_path(cfg, "data_dir") / "bundles"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        out_path = bundle_dir / f"lease_{clean_id}.zip"
        res = export_diagnostic_bundle(
            output_path=out_path,
            include_clean_dry_run=bool(payload.get("include_clean_dry_run", True)),
            cfg=cfg,
        )
        return bool(res.get("ok")), "completed" if res.get("ok") else "failed", dict(res)

    if raw_type in _AUDIT_MODES:
        chain = verify_audit_chain(cfg=cfg)
        ok = bool(chain.get("ok", True))
        return ok, "completed" if ok else "failed", dict(chain)

    # Approval-gated local execution: never auto-approves; local approvals/approved/ remains authoritative.
    action_type = str(payload.get("action_type") or (raw_type if raw_type in ALLOWED_ACTION_TYPES else "")).strip()
    approval_id = str(lease.get("approval_id") or payload.get("approval_id") or payload.get("req_id") or "").strip()
    if raw_type == "approved_action" or action_type in ALLOWED_ACTION_TYPES:
        if action_type in UNIMPLEMENTED_ACTION_TYPES:
            return (
                False,
                "refused_unsupported",
                {
                    "reason": f"Action type {action_type!r} is unimplemented and refused by policy.",
                    "action_type": action_type,
                },
            )
        approved_path = _find_approved_for_lease(action_type, approval_id, cfg)
        if approved_path is not None:
            exec_res = execute_approved_request(approved_path, cfg=cfg)
            exec_ok = bool(exec_res.get("ok") and exec_res.get("executed"))
            exec_status = "completed" if exec_ok else ("refused_unsupported" if exec_res.get("status") == "no_executor" else "failed")
            return exec_ok, exec_status, dict(exec_res)

        if action_type in ALLOWED_ACTION_TYPES:
            decision = require_or_queue(
                action_type=action_type,
                source=f"lease:{clean_id}",
                description=str(lease.get("summary") or payload.get("description") or f"Remote lease {clean_id}"),
                payload=dict(payload),
                cfg=cfg,
            )
            pending_name = decision.pending_file.name if decision.pending_file else None
            return (
                False,
                "refused_approval",
                {
                    "reason": "Local human approval in approvals/approved/ is required before execution.",
                    "action_type": action_type,
                    "pending_request": pending_name,
                },
            )
        return (
            False,
            "refused_approval",
            {
                "reason": f"Matching approved request not found locally in approvals/approved/ (approval_id={approval_id or 'none'}).",
            },
        )

    return (
        False,
        "refused_unsupported",
        {
            "reason": f"Unsupported or disallowed lease task_type: {raw_type or 'missing'}",
            "task_type": raw_type,
        },
    )


def execute_lease(
    lease: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    endpoint: str | None = None,
    secret_literals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Execute one leased task locally with STOP supremacy, approval checks, and idempotency."""
    config = cfg or load_config()
    pre = _preflight_enrolled(
        config,
        operation="lease_execute",
        state_dir=state_dir,
        endpoint=endpoint,
        secret_literals=secret_literals,
    )
    if isinstance(pre, dict):
        return pre
    state_data, material, paths = pre
    all_secrets = tuple(s for s in (*secret_literals, str(material.get("private_key_b64") or "")) if s)

    if not isinstance(lease, dict):
        return _scrub_secrets(
            {"ok": False, "status": "invalid_request", "operation": "lease_execute", "error": "Lease payload must be a dict."},
            all_secrets,
        )

    raw_id = lease.get("lease_id") or lease.get("task_id")
    try:
        clean_id = _clean_lease_id(str(raw_id or ""))
        attempt_num = _normalize_attempt(lease.get("attempt", 1))
    except ValueError as exc:
        return _scrub_secrets(
            {"ok": False, "status": "invalid_request", "operation": "lease_execute", "error": str(exc)},
            all_secrets,
        )

    agent_id = str(state_data["agent_id"])
    exec_idem_key = str(lease.get("idempotency_key") or "").strip() or derive_idempotency_key(
        agent_id,
        clean_id,
        attempt=attempt_num,
        operation="execute",
    )
    ledger_path = paths["state_dir"] / LEASE_STATE_FILENAME
    with file_lock(ledger_path):
        ledger = _load_lease_ledger(ledger_path)
    existing = ledger["leases"].get(clean_id)
    if isinstance(existing, dict):
        same_attempt = int(existing.get("attempt") or 0) == attempt_num
        same_key = existing.get("execution_idempotency_key") == exec_idem_key
        prev_status = str(existing.get("execution_status") or "")
        if (same_attempt or same_key) and prev_status in _TERMINAL_EXEC_STATUSES:
            return _scrub_secrets(
                {
                    "ok": prev_status == "completed",
                    "status": prev_status,
                    "operation": "lease_execute",
                    "lease_id": clean_id,
                    "attempt": attempt_num,
                    "idempotency_key": exec_idem_key,
                    "duplicate_skipped": True,
                    "re_executed": False,
                    "reported": bool(existing.get("reported", False)),
                    "result": dict(existing.get("result") or {}),
                    "audit_entry_hash": existing.get("audit_entry_hash"),
                    "ledger_path": str(ledger_path),
                },
                all_secrets,
            )

    if is_stopped(config):
        return _stopped_response(config, "lease_execute", all_secrets)

    task_ok, task_status, task_result = _run_leased_task_body(lease, cfg=config, clean_id=clean_id)
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    scrubbed_result = _scrub_secrets(task_result, all_secrets)

    append_action(
        action="phase3_lease_execute",
        risk_level="read_only" if task_ok else "risky",
        status="ok" if task_ok else task_status,
        detail={
            "lease_id": clean_id,
            "attempt": attempt_num,
            "idempotency_key": exec_idem_key,
            "task_status": task_status,
        },
        cfg=config,
    )
    audit_hash, _audit_seq = _read_audit_head(config)

    _update_ledger_entry(
        ledger_path,
        clean_id,
        {
            "lease_id": clean_id,
            "attempt": attempt_num,
            "execution_idempotency_key": exec_idem_key,
            "execution_status": task_status,
            "executed_at": now_utc,
            "result": scrubbed_result,
            "audit_entry_hash": audit_hash,
            "reported": False,
            "lease_state": task_status,
            "updated_at": now_utc,
        },
        secret_literals=all_secrets,
    )

    return _scrub_secrets(
        {
            "ok": task_ok,
            "status": task_status,
            "operation": "lease_execute",
            "lease_id": clean_id,
            "attempt": attempt_num,
            "idempotency_key": exec_idem_key,
            "duplicate_skipped": False,
            "re_executed": True,
            "reported": False,
            "result": scrubbed_result,
            "audit_entry_hash": audit_hash,
            "ledger_path": str(ledger_path),
        },
        all_secrets,
    )


def process_lease_cycle(
    lease: dict[str, Any] | None = None,
    *,
    lease_id: str | None = None,
    renew_before_exec: bool = False,
    release_on_failure: bool = False,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Poll (if needed), optionally renew, execute idempotently, and report one task lease."""
    config = cfg or load_config()
    session_token = _resolve_session_token(token, token_env)
    secrets_tuple = tuple(s for s in (session_token or "",) if s)
    pre = _preflight_enrolled(
        config,
        operation="lease_cycle",
        state_dir=state_dir,
        endpoint=endpoint,
        secret_literals=secrets_tuple,
    )
    if isinstance(pre, dict):
        return pre
    state_data, _material, paths = pre
    agent_id = str(state_data["agent_id"])

    poll_res: dict[str, Any] | None = None
    active_lease = dict(lease) if isinstance(lease, dict) else None
    if active_lease is None and lease_id is not None:
        try:
            clean_id = _clean_lease_id(lease_id)
        except ValueError as exc:
            return _scrub_secrets({"ok": False, "status": "invalid_request", "error": str(exc)})
        active_lease = {"lease_id": clean_id, "task_type": "diag_scan", "attempt": 1}
    elif active_lease is None:
        poll_res = poll_lease(
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            dry_run=dry_run,
            timeout_seconds=timeout_seconds,
            cfg=config,
            state_dir=state_dir,
        )
        if not poll_res.get("ok") or dry_run:
            return _scrub_secrets(
                {
                    "ok": bool(poll_res.get("ok")),
                    "dry_run": bool(dry_run),
                    "status": str(poll_res.get("status") or "error"),
                    "poll": poll_res,
                }
            )
        if not poll_res.get("lease_granted") or not isinstance(poll_res.get("lease"), dict):
            return _scrub_secrets(
                {
                    "ok": True,
                    "dry_run": False,
                    "status": "no_work",
                    "poll": poll_res,
                },
                secrets_tuple,
            )
        active_lease = dict(poll_res["lease"])

    if is_stopped(config):
        return _stopped_response(config, "lease_cycle", secrets_tuple)

    try:
        clean_id = _clean_lease_id(str(active_lease.get("lease_id") or active_lease.get("task_id") or ""))
        attempt_num = _normalize_attempt(active_lease.get("attempt", 1))
    except ValueError as exc:
        return _scrub_secrets({"ok": False, "status": "invalid_request", "error": str(exc)})

    renew_res: dict[str, Any] | None = None
    if renew_before_exec:
        renew_res = renew_lease(
            clean_id,
            attempt=attempt_num,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            dry_run=dry_run,
            timeout_seconds=timeout_seconds,
            cfg=config,
            state_dir=state_dir,
        )
        if not renew_res.get("ok"):
            return _scrub_secrets(
                {
                    "ok": False,
                    "status": str(renew_res.get("status") or "error"),
                    "lease_id": clean_id,
                    "attempt": attempt_num,
                    "poll": poll_res,
                    "renew": renew_res,
                },
                secrets_tuple,
            )
        if is_stopped(config):
            return _stopped_response(config, "lease_cycle", secrets_tuple)

    if dry_run:
        res_idem = derive_idempotency_key(agent_id, clean_id, attempt=attempt_num, operation="result")
        report_preview = report_lease_result(
            clean_id,
            task_status="dry_run",
            result_payload={"preview": True, "task_type": active_lease.get("task_type")},
            attempt=attempt_num,
            idempotency_key=res_idem,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            dry_run=True,
            timeout_seconds=timeout_seconds,
            cfg=config,
            state_dir=state_dir,
        )
        return _scrub_secrets(
            {
                "ok": bool(report_preview.get("ok")),
                "dry_run": True,
                "status": "dry_run" if report_preview.get("ok") else str(report_preview.get("status")),
                "lease_id": clean_id,
                "attempt": attempt_num,
                "renew": renew_res,
                "report": report_preview,
            }
        )

    exec_res = execute_lease(
        active_lease,
        cfg=config,
        state_dir=state_dir,
        endpoint=endpoint,
        secret_literals=secrets_tuple,
    )
    if exec_res.get("status") in ("stopped", "not_enrolled", "invalid_request"):
        return exec_res

    if exec_res.get("duplicate_skipped") and exec_res.get("reported"):
        return _scrub_secrets(
            {
                "ok": bool(exec_res.get("ok")),
                "status": "already_completed",
                "duplicate": True,
                "re_executed": False,
                "lease_id": clean_id,
                "attempt": attempt_num,
                "poll": poll_res,
                "renew": renew_res,
                "execution": exec_res,
            }
        )

    res_idem = derive_idempotency_key(agent_id, clean_id, attempt=attempt_num, operation="result")
    report_res = report_lease_result(
        clean_id,
        task_status=str(exec_res.get("status") or "failed"),
        result_payload=dict(exec_res.get("result") or {}),
        attempt=attempt_num,
        idempotency_key=res_idem,
        audit_entry_hash=exec_res.get("audit_entry_hash"),
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=False,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )

    release_res: dict[str, Any] | None = None
    if release_on_failure and not report_res.get("ok") and report_res.get("status") not in ("stopped", "not_enrolled"):
        release_res = release_lease(
            clean_id,
            reason=f"report_{report_res.get('status') or 'failed'}",
            attempt=attempt_num,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            dry_run=False,
            timeout_seconds=timeout_seconds,
            cfg=config,
            state_dir=state_dir,
        )

    overall_ok = bool(report_res.get("ok"))
    final_status = str(exec_res.get("status") if overall_ok and not exec_res.get("ok") else report_res.get("status") or "error")
    return _scrub_secrets(
        {
            "ok": overall_ok,
            "task_ok": bool(exec_res.get("ok")),
            "reported": overall_ok,
            "dry_run": False,
            "status": final_status,
            "duplicate": bool(exec_res.get("duplicate_skipped")),
            "re_executed": bool(exec_res.get("re_executed", True)),
            "lease_id": clean_id,
            "attempt": attempt_num,
            "poll": poll_res,
            "renew": renew_res,
            "execution": exec_res,
            "report": report_res,
            "release": release_res,
            "ledger_path": str(paths["state_dir"] / LEASE_STATE_FILENAME),
        },
        secrets_tuple,
    )


def run_worker(
    *,
    action: str = "run",
    lease_id: str | None = None,
    max_cycles: int = 1,
    interval_seconds: float = 5.0,
    reason: str = "worker_release",
    extend_seconds: int = DEFAULT_LEASE_EXTEND_S,
    renew_before_exec: bool = False,
    release_on_failure: bool = False,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_LEASE_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
) -> dict[str, Any]:
    """Run bounded lease worker actions/cycles safely under STOP & enrollment controls."""
    config = cfg or load_config()
    secrets_tuple = _token_secrets(token, token_env)
    norm_action = str(action or "run").strip().lower()
    if norm_action not in ("run", "renew", "release", "report"):
        raise ValueError(f"Unsupported lease worker action: {norm_action}")

    if norm_action in ("renew", "release", "report"):
        if is_stopped(config):
            return _stopped_response(config, f"lease_{norm_action}", secrets_tuple)
        if not lease_id:
            return _scrub_secrets(
                {"ok": False, "status": "invalid_request", "action": norm_action, "error": f"--lease-id is required for action={norm_action}"},
                secrets_tuple,
            )
        if norm_action == "renew":
            res = renew_lease(
                lease_id,
                extend_seconds=extend_seconds,
                endpoint=endpoint,
                token=token,
                token_env=token_env,
                dry_run=dry_run,
                timeout_seconds=timeout_seconds,
                cfg=config,
                state_dir=state_dir,
            )
        elif norm_action == "release":
            res = release_lease(
                lease_id,
                reason=reason,
                endpoint=endpoint,
                token=token,
                token_env=token_env,
                dry_run=dry_run,
                timeout_seconds=timeout_seconds,
                cfg=config,
                state_dir=state_dir,
            )
        else:
            res = report_lease_result(
                lease_id,
                task_status="completed",
                result_payload={"manual_report": True},
                endpoint=endpoint,
                token=token,
                token_env=token_env,
                dry_run=dry_run,
                timeout_seconds=timeout_seconds,
                cfg=config,
                state_dir=state_dir,
            )
        res["action"] = norm_action
        return _scrub_secrets(res, secrets_tuple)

    total_cycles = max(1, int(max_cycles))
    sleeper = sleep_fn or time.sleep
    history: list[dict[str, Any]] = []
    overall_ok = True
    final_status = "no_work"

    for idx in range(1, total_cycles + 1):
        if is_stopped(config):
            stopped = _stopped_response(config, "lease_cycle")
            history.append({"cycle": idx, "result": stopped})
            overall_ok = False
            final_status = "stopped"
            break

        cycle_res = process_lease_cycle(
            lease_id=lease_id,
            renew_before_exec=renew_before_exec,
            release_on_failure=release_on_failure,
            endpoint=endpoint,
            token=token,
            token_env=token_env,
            dry_run=dry_run,
            timeout_seconds=timeout_seconds,
            cfg=config,
            state_dir=state_dir,
        )
        history.append({"cycle": idx, "result": cycle_res})
        final_status = str(cycle_res.get("status") or ("ok" if cycle_res.get("ok") else "error"))
        if not cycle_res.get("ok"):
            overall_ok = False
            if final_status in ("stopped", "not_enrolled", "invalid_config", "auth_error", "invalid_request"):
                break
        if lease_id is not None:
            break
        if is_stopped(config):
            overall_ok = False
            final_status = "stopped"
            break
        if idx < total_cycles and float(interval_seconds) > 0:
            sleeper(float(interval_seconds))

    return _scrub_secrets(
        {
            "ok": overall_ok,
            "dry_run": bool(dry_run),
            "stop_active": final_status == "stopped" or is_stopped(config),
            "action": "run",
            "status": final_status,
            "cycles_completed": len(history),
            "last_cycle": history[-1]["result"] if history else None,
            "cycles": history,
        },
        secrets_tuple,
    )


def format_worker_summary(result: dict[str, Any]) -> str:
    """Format concise non-secret summary for lease worker CLI output."""
    lines = ["=== JARVIS LEASE WORKER ==="]
    status = str(result.get("status") or ("ok" if result.get("ok") else "error")).upper()
    lines.append(f"Status: {status} (ok={bool(result.get('ok'))}, action={result.get('action', 'run')})")
    if result.get("lease_id"):
        lines.append(f"Lease: {result.get('lease_id')} (attempt={result.get('attempt', 1)})")
    if result.get("cycles_completed") is not None:
        lines.append(f"Cycles: {result.get('cycles_completed')}")
    if result.get("error"):
        lines.append(f"Error: {result.get('error')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-worker",
        description="Execute, renew, release, and report Phase III control-plane task leases safely.",
    )
    parser.add_argument(
        "--control-plane",
        "--endpoint",
        dest="endpoint",
        default=None,
        help="Optional control-plane URL override over enrolled endpoint",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Session/bearer token (kept in memory only; prefer --token-env)",
    )
    parser.add_argument(
        "--token-env",
        default=None,
        help="Environment variable name holding the session/bearer token",
    )
    parser.add_argument(
        "--action",
        choices=("run", "renew", "release", "report"),
        default="run",
        help="Lease action: run (poll/execute/report), renew, release, or report (default: run)",
    )
    parser.add_argument("--lease-id", default=None, help="Target lease ID for renew/release/report or targeted run")
    parser.add_argument("--once", action="store_true", help="Run a single worker cycle")
    parser.add_argument("--max-cycles", type=int, default=1, help="Maximum bounded worker cycles (default: 1)")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between poll cycles when --max-cycles > 1")
    parser.add_argument("--extend-seconds", type=int, default=DEFAULT_LEASE_EXTEND_S, help="Lease renewal extension seconds")
    parser.add_argument("--reason", default="worker_release", help="Reason string for --action release")
    parser.add_argument("--renew-before-exec", action="store_true", help="Renew lease before executing task")
    parser.add_argument("--release-on-failure", action="store_true", help="Release lease if result reporting fails")
    parser.add_argument("--dry-run", action="store_true", help="Prepare signed payloads without network traffic")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_LEASE_TIMEOUT_S,
        help="Outbound HTTPS timeout seconds (default: 15.0)",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Optional override directory holding agent identity & lease state",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    want_json = bool(args.json)
    resolved_tok = _resolve_session_token(args.token, args.token_env) or ""
    secret_literals = tuple(s for s in (args.token or "", resolved_tok) if s)

    try:
        cycles = 1 if args.once else int(args.max_cycles)
        if cycles < 1:
            raise ValueError("--max-cycles must be >= 1.")
        timeout_val = float(args.timeout)
        if timeout_val <= 0:
            raise ValueError("--timeout must be greater than 0.")
        extend_val = int(args.extend_seconds)
        if extend_val < 1:
            raise ValueError("--extend-seconds must be >= 1.")
        interval_val = float(args.interval)
        if interval_val < 0:
            raise ValueError("--interval must be >= 0.")

        res = run_worker(
            action=args.action,
            lease_id=args.lease_id,
            max_cycles=cycles,
            interval_seconds=interval_val,
            reason=args.reason,
            extend_seconds=extend_val,
            renew_before_exec=bool(args.renew_before_exec),
            release_on_failure=bool(args.release_on_failure),
            endpoint=args.endpoint,
            token=args.token,
            token_env=args.token_env,
            dry_run=bool(args.dry_run),
            timeout_seconds=timeout_val,
            cfg=cfg,
            state_dir=args.state_dir,
        )
    except ValueError as exc:
        err = _scrub_secrets(
            {"ok": False, "status": "invalid_request", "error": str(exc)},
            secret_literals,
        )
        print(json.dumps(err, indent=2, ensure_ascii=False) if want_json else f"ERROR: {err['error']}")
        return 1

    if want_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(format_worker_summary(res))

    if res.get("status") == "stopped":
        return 2
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

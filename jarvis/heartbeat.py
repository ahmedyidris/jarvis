"""Phase III Step 2: Enrolled agent outbound heartbeat & lease/task polling client.

Uses Python standard library only. Requires a valid local enrollment state created
by `jarvis enroll`, respects `~/jarvis/STOP` supremacy, signs outbound claims using
the local agent identity keypair, and strictly redacts all tokens and private keys.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from jarvis import __version__
from jarvis.config import get_path, load_config
from jarvis.enroll import (
    _atomic_write_json,
    _load_existing_key_material,
    _scrub_secrets,
    resolve_enroll_paths,
    sign_claim,
)
from jarvis.safety import file_lock, get_stop_file, is_stopped, read_meminfo, redact_text, verify_audit_chain

DEFAULT_HEARTBEAT_TIMEOUT_S = 15.0
DEFAULT_HEARTBEAT_INTERVAL_S = 60.0
_DEFAULT_GENESIS_HASH = "0" * 64
_KNOWN_AGENT_SUFFIXES = (
    "/v1/agents/enroll",
    "/v1/agents/heartbeat",
    "/v1/agents/lease",
    "/v1/agents/leases",
    "/agents/enroll",
    "/agents/heartbeat",
    "/agents/lease",
    "/enroll",
    "/heartbeat",
    "/lease",
)


def normalize_control_plane_endpoint(endpoint: str | None, action_suffix: str) -> str:
    """Validate and map a control-plane base/enroll URL to `/v1/agents/<action_suffix>`."""
    raw = str(endpoint or "").strip()
    if not raw:
        raise ValueError("Control plane endpoint URL is missing.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid control-plane URL (expected http/https with host): {redact_text(raw, preserve_home=True)}"
        )
    if parsed.username or parsed.password:
        raise ValueError("Control-plane URL must not embed username or password credentials.")
    path = parsed.path.rstrip("/")
    clean_suffix = action_suffix.strip("/")

    if path.endswith(f"/{clean_suffix}"):
        new_path = path
    else:
        path = re.sub(r"(?:/v1)?(?:/agents)?/leases/[^/]+/(?:renew|release|result)$", "", path)
        for known in _KNOWN_AGENT_SUFFIXES:
            if path.endswith(known):
                path = path[: -len(known)]
                break
        path = path.rstrip("/")
        if not path:
            new_path = f"/v1/agents/{clean_suffix}"
        elif path.endswith("/v1"):
            new_path = f"{path}/agents/{clean_suffix}"
        else:
            new_path = f"{path}/v1/agents/{clean_suffix}"

    return urllib.parse.urlunparse((parsed.scheme.lower(), parsed.netloc, new_path, "", "", ""))


def _resolve_session_token(token: str | None, token_env: str | None) -> str | None:
    if token is not None and str(token).strip():
        return str(token).strip()
    if token_env:
        val = os.environ.get(str(token_env).strip(), "").strip()
        return val or None
    for env_name in ("JARVIS_AGENT_TOKEN", "JARVIS_CONTROL_PLANE_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return None


def _load_enrolled_context(
    cfg: dict[str, Any],
    *,
    state_dir: str | Path | None = None,
    endpoint_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]] | dict[str, Any]:
    """Validate enrollment state & local keypair, or return structured not_enrolled error."""
    paths = resolve_enroll_paths(cfg, state_dir=state_dir)
    state_file = paths["state_file"]
    key_file = paths["key_file"]

    if not state_file.is_file() or not key_file.is_file():
        return _scrub_secrets(
            {
                "ok": False,
                "status": "not_enrolled",
                "error": "Agent is not enrolled locally; run `jarvis enroll` first.",
                "state_path": str(state_file),
                "key_path": str(key_file),
            }
        )

    try:
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _scrub_secrets(
            {
                "ok": False,
                "status": "not_enrolled",
                "error": f"Unreadable enrollment state: {redact_text(str(exc), preserve_home=True)}",
                "state_path": str(state_file),
                "key_path": str(key_file),
            }
        )

    if not isinstance(state_data, dict) or state_data.get("status") != "enrolled":
        return _scrub_secrets(
            {
                "ok": False,
                "status": "not_enrolled",
                "error": "Agent enrollment state is incomplete or not active; run `jarvis enroll` first.",
                "state_path": str(state_file),
                "key_path": str(key_file),
            }
        )

    agent_id = str(state_data.get("agent_id") or "").strip()
    raw_endpoint = (
        endpoint_override
        or state_data.get("endpoint")
        or (cfg.get("control_plane") or {}).get("endpoint")
        or os.environ.get("JARVIS_CONTROL_PLANE_URL")
        or ""
    ).strip()
    if not agent_id or not raw_endpoint:
        return _scrub_secrets(
            {
                "ok": False,
                "status": "not_enrolled",
                "error": "Enrollment state missing required agent_id or endpoint.",
                "state_path": str(state_file),
                "key_path": str(key_file),
            }
        )

    try:
        material = _load_existing_key_material(key_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _scrub_secrets(
            {
                "ok": False,
                "status": "not_enrolled",
                "error": f"Invalid agent keypair: {redact_text(str(exc), preserve_home=True)}",
                "state_path": str(state_file),
                "key_path": str(key_file),
            }
        )

    state_out = dict(state_data)
    state_out["endpoint"] = raw_endpoint
    return state_out, material, paths


def _read_audit_head(cfg: dict[str, Any]) -> tuple[str, int]:
    """Read last SHA-256 entry hash and sequence count from actions.jsonl cleanly."""
    chain = verify_audit_chain(cfg=cfg)
    total = int(chain.get("total_entries") or 0)
    actions_path = get_path(cfg, "logs_dir") / "actions.jsonl"
    head_hash = _DEFAULT_GENESIS_HASH
    if actions_path.is_file():
        try:
            for line in reversed(actions_path.read_text(encoding="utf-8", errors="replace").splitlines()):
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict) and obj.get("entry_hash"):
                    head_hash = str(obj["entry_hash"])
                break
        except (OSError, json.JSONDecodeError):
            pass
    return head_hash, total


def _build_heartbeat_telemetry(cfg: dict[str, Any]) -> dict[str, Any]:
    """Collect safe, read-only runtime telemetry matching docs/PHASE3_SPEC.md."""
    mem = read_meminfo()
    head_hash, seq_no = _read_audit_head(cfg)
    router_summary = "offline_fallback"
    try:
        from jarvis.model_router import format_router_status_line, select_model

        decision = select_model(config=cfg, probe_ollama=False)
        router_summary = redact_text(format_router_status_line(decision), preserve_home=True)
    except Exception:
        pass
    return {
        "stop_active": False,
        "jarvis_version": __version__,
        "ram_available_mb": int(mem.get("available_mb", 0)),
        "audit_head_hash": head_hash,
        "audit_seq_no": seq_no,
        "router_summary": router_summary,
    }


def _extract_retry_after(headers: Any) -> int | None:
    if headers is None:
        return None
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("Retry-After")
    if raw is not None and str(raw).strip().isdigit():
        return max(1, int(str(raw).strip()))
    return None


def _signed_post(
    *,
    operation: str,
    action_suffix: str,
    payload: dict[str, Any],
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    config = cfg or load_config()
    session_token = _resolve_session_token(token, token_env)
    early_secrets = tuple(s for s in (session_token or "",) if s)

    if is_stopped(config):
        stop_path = redact_text(str(get_stop_file(config)), preserve_home=True)
        return _scrub_secrets(
            {
                "ok": False,
                "status": "stopped",
                "stop_active": True,
                "operation": operation,
                "error": f"Kill switch active ({stop_path}); refusing outbound {operation}.",
            },
            early_secrets,
        )

    loaded = _load_enrolled_context(config, state_dir=state_dir, endpoint_override=endpoint)
    if isinstance(loaded, dict):
        loaded["operation"] = operation
        return _scrub_secrets(loaded, early_secrets)

    state_data, material, paths = loaded
    secret_literals = tuple(
        s
        for s in (
            session_token or "",
            str(material.get("private_key_b64") or ""),
        )
        if s
    )

    try:
        target_url = normalize_control_plane_endpoint(state_data["endpoint"], action_suffix)
    except ValueError as exc:
        return _scrub_secrets(
            {
                "ok": False,
                "status": "invalid_config",
                "operation": operation,
                "agent_id": state_data.get("agent_id"),
                "error": str(exc),
            },
            secret_literals,
        )

    agent_id = str(state_data["agent_id"])
    tenant_id = str(state_data.get("tenant_id") or "").strip() or None
    nonce = secrets.token_urlsafe(18)
    issued_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    claim = f"{agent_id}:{nonce}:{issued_at}:{operation}:{target_url}"
    signature = sign_claim(material, claim.encode("utf-8"))

    outbound = dict(payload)
    outbound.update(
        {
            "agent_id": agent_id,
            "key_fingerprint": material["public_key_fingerprint"],
            "nonce": nonce,
            "issued_at": issued_at,
            "signature": signature,
        }
    )
    if tenant_id is not None:
        outbound["tenant_id"] = tenant_id

    if dry_run:
        return _scrub_secrets(
            {
                "ok": True,
                "dry_run": True,
                "status": "dry_run",
                "operation": operation,
                "endpoint": target_url,
                "agent_id": agent_id,
                "tenant_id": tenant_id,
                "public_key_fingerprint": material["public_key_fingerprint"],
                "algorithm": material["algorithm"],
                "token_provided": bool(session_token),
                "nonce": nonce,
                "issued_at": issued_at,
                "payload": outbound,
                "state_path": str(paths["state_file"]),
            },
            secret_literals,
        )

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"Jarvis/{__version__}",
        "X-Jarvis-Agent-Id": agent_id,
        "X-Jarvis-Key-Fingerprint": material["public_key_fingerprint"],
        "X-Jarvis-Key-Algorithm": material["algorithm"],
        "X-Jarvis-Nonce": nonce,
        "X-Jarvis-Timestamp": issued_at,
        "X-Jarvis-Signature": signature,
    }
    if extra_headers:
        for k, v in extra_headers.items():
            key_str = str(k).strip()
            if key_str and key_str.lower() != "authorization" and v is not None:
                headers[key_str] = str(v)
    if session_token is not None:
        headers["Authorization"] = f"Bearer {session_token}"

    if is_stopped(config):
        stop_path = redact_text(str(get_stop_file(config)), preserve_home=True)
        return _scrub_secrets(
            {
                "ok": False,
                "status": "stopped",
                "stop_active": True,
                "operation": operation,
                "error": f"Kill switch active ({stop_path}); refusing outbound {operation}.",
            },
            secret_literals,
        )

    req = urllib.request.Request(
        target_url,
        data=json.dumps(outbound, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout_seconds)) as resp:
            http_status = int(getattr(resp, "status", 200) or 200)
            raw_body = resp.read().decode("utf-8", errors="replace") if http_status != 204 else ""
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        detail = redact_text(err_body or str(exc.reason or exc), preserve_home=True)
        if code in (401, 403):
            err_status = "auth_error"
            retryable = False
        elif code == 404:
            err_status = "not_found"
            retryable = False
        elif code == 409:
            err_status = "conflict"
            retryable = False
        elif code == 429:
            err_status = "rate_limited"
            retryable = True
        else:
            err_status = "http_error"
            retryable = code >= 500
        err_payload: dict[str, Any] = {
            "ok": False,
            "dry_run": False,
            "status": err_status,
            "http_status": code,
            "retryable": retryable,
            "operation": operation,
            "endpoint": target_url,
            "agent_id": agent_id,
            "tenant_id": tenant_id,
            "error": f"HTTP {code}: {detail}",
        }
        if code == 429:
            err_payload["retry_after_sec"] = _extract_retry_after(getattr(exc, "headers", None))
        return _scrub_secrets(err_payload, secret_literals)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return _scrub_secrets(
            {
                "ok": False,
                "dry_run": False,
                "status": "network_error",
                "retryable": True,
                "operation": operation,
                "endpoint": target_url,
                "agent_id": agent_id,
                "tenant_id": tenant_id,
                "error": redact_text(str(exc), preserve_home=True),
            },
            secret_literals,
        )

    server_data: dict[str, Any] = {}
    if raw_body.strip():
        try:
            parsed_json = json.loads(raw_body)
            if isinstance(parsed_json, dict):
                server_data = parsed_json
        except json.JSONDecodeError:
            server_data = {}

    return _scrub_secrets(
        {
            "ok": True,
            "dry_run": False,
            "http_status": http_status,
            "operation": operation,
            "endpoint": target_url,
            "agent_id": agent_id,
            "tenant_id": tenant_id,
            "public_key_fingerprint": material["public_key_fingerprint"],
            "server_data": server_data,
            "state_data": state_data,
            "state_path": str(paths["state_file"]),
        },
        secret_literals,
    )


def send_heartbeat(
    *,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Send an outbound signed heartbeat from an enrolled agent to `/v1/agents/heartbeat`."""
    config = cfg or load_config()
    telemetry = _build_heartbeat_telemetry(config)
    res = _signed_post(
        operation="heartbeat",
        action_suffix="heartbeat",
        payload=telemetry,
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )
    if not res.get("ok") or dry_run:
        return res

    if is_stopped(config):
        return _scrub_secrets(
            {
                "ok": False,
                "status": "stopped",
                "stop_active": True,
                "operation": "heartbeat",
                "error": f"Kill switch active ({redact_text(str(get_stop_file(config)), preserve_home=True)}); halting heartbeat state update.",
            }
        )

    sdata = res.pop("server_data", {}) or {}
    fallback_state = dict(res.pop("state_data", {}) or {})
    state_path = Path(res["state_path"])
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with file_lock(state_path):
        try:
            fresh = json.loads(state_path.read_text(encoding="utf-8"))
            state_data = dict(fresh) if isinstance(fresh, dict) else fallback_state
        except (OSError, json.JSONDecodeError):
            state_data = fallback_state
        hb_interval = int(sdata.get("heartbeat_interval_sec") or state_data.get("heartbeat_interval_sec") or DEFAULT_HEARTBEAT_INTERVAL_S)
        state_data["last_heartbeat_at"] = now_utc
        state_data["heartbeat_interval_sec"] = hb_interval
        _atomic_write_json(state_path, _scrub_secrets(state_data), secret_mode=False)

    res.update(
        {
            "status": "ok",
            "heartbeat_at": now_utc,
            "heartbeat_interval_sec": hb_interval,
            "server_time": sdata.get("server_time"),
            "diag_commands": list(sdata.get("diag_commands") or []),
            "approved_actions": list(sdata.get("approved_actions") or []),
        }
    )
    return _scrub_secrets(res)


def poll_lease(
    *,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Poll the control plane once for a bounded task/diagnostic lease."""
    config = cfg or load_config()
    mem = read_meminfo()
    res = _signed_post(
        operation="lease",
        action_suffix="lease",
        payload={
            "capabilities": ["diag_scan", "diag_bundle"],
            "ram_available_mb": int(mem.get("available_mb", 0)),
            "stop_active": False,
        },
        endpoint=endpoint,
        token=token,
        token_env=token_env,
        dry_run=dry_run,
        timeout_seconds=timeout_seconds,
        cfg=config,
        state_dir=state_dir,
    )
    if not res.get("ok") or dry_run:
        return res

    if is_stopped(config):
        return _scrub_secrets(
            {
                "ok": False,
                "status": "stopped",
                "stop_active": True,
                "operation": "lease",
                "error": f"Kill switch active ({redact_text(str(get_stop_file(config)), preserve_home=True)}); halting lease state update.",
            }
        )

    http_status = int(res.get("http_status") or 200)
    sdata = res.pop("server_data", {}) or {}
    fallback_state = dict(res.pop("state_data", {}) or {})
    state_path = Path(res["state_path"])
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    raw_lease = sdata.get("lease") if isinstance(sdata.get("lease"), dict) else None
    if raw_lease is None and (sdata.get("lease_id") or sdata.get("task_id")):
        raw_lease = sdata

    lease_granted = http_status != 204 and raw_lease is not None and str(sdata.get("status") or "").lower() not in ("no_work", "idle")
    with file_lock(state_path):
        try:
            fresh = json.loads(state_path.read_text(encoding="utf-8"))
            state_data = dict(fresh) if isinstance(fresh, dict) else fallback_state
        except (OSError, json.JSONDecodeError):
            state_data = fallback_state
        state_data["last_lease_poll_at"] = now_utc
        if lease_granted and raw_lease is not None:
            state_data["last_lease_id"] = raw_lease.get("lease_id") or raw_lease.get("task_id")
        _atomic_write_json(state_path, _scrub_secrets(state_data), secret_mode=False)

    res.update(
        {
            "status": "lease_granted" if lease_granted else "no_work",
            "polled_at": now_utc,
            "lease_granted": lease_granted,
            "lease": raw_lease if lease_granted else None,
        }
    )
    return _scrub_secrets(res)


def run_loop(
    *,
    mode: str = "both",
    max_cycles: int = 1,
    interval_seconds: float | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
) -> dict[str, Any]:
    """Run bounded heartbeat/lease polling cycles (never infinite when max_cycles >= 1)."""
    config = cfg or load_config()
    total_cycles = max(1, int(max_cycles))
    norm_mode = str(mode or "both").strip().lower()
    if norm_mode not in ("heartbeat", "lease", "both"):
        raise ValueError(f"Unsupported heartbeat mode: {norm_mode}")

    sleeper = sleep_fn or time.sleep
    history: list[dict[str, Any]] = []
    last_hb: dict[str, Any] | None = None
    last_lease: dict[str, Any] | None = None
    overall_ok = True
    final_status = "ok"

    for idx in range(1, total_cycles + 1):
        if is_stopped(config):
            stop_path = redact_text(str(get_stop_file(config)), preserve_home=True)
            stopped = _scrub_secrets(
                {
                    "ok": False,
                    "status": "stopped",
                    "stop_active": True,
                    "error": f"Kill switch active ({stop_path}); halting heartbeat loop.",
                }
            )
            history.append({"cycle": idx, "heartbeat": stopped})
            overall_ok = False
            final_status = "stopped"
            break

        cycle_rec: dict[str, Any] = {"cycle": idx}
        hb_res: dict[str, Any] | None = None
        lease_res: dict[str, Any] | None = None

        if norm_mode in ("heartbeat", "both"):
            hb_res = send_heartbeat(
                endpoint=endpoint,
                token=token,
                token_env=token_env,
                dry_run=dry_run,
                timeout_seconds=timeout_seconds,
                cfg=config,
                state_dir=state_dir,
            )
            cycle_rec["heartbeat"] = hb_res
            last_hb = hb_res
            if not hb_res.get("ok"):
                overall_ok = False
                final_status = str(hb_res.get("status") or "error")
                history.append(cycle_rec)
                if final_status in ("stopped", "not_enrolled", "invalid_config", "auth_error"):
                    break

        if norm_mode in ("lease", "both") and final_status not in ("stopped", "not_enrolled", "invalid_config", "auth_error"):
            if is_stopped(config):
                stop_path = redact_text(str(get_stop_file(config)), preserve_home=True)
                stopped_mid = _scrub_secrets(
                    {
                        "ok": False,
                        "status": "stopped",
                        "stop_active": True,
                        "error": f"Kill switch active ({stop_path}); halting before lease poll.",
                    }
                )
                cycle_rec["lease"] = stopped_mid
                last_lease = stopped_mid
                overall_ok = False
                final_status = "stopped"
                history.append(cycle_rec)
                break
            lease_res = poll_lease(
                endpoint=endpoint,
                token=token,
                token_env=token_env,
                dry_run=dry_run,
                timeout_seconds=timeout_seconds,
                cfg=config,
                state_dir=state_dir,
            )
            cycle_rec["lease"] = lease_res
            last_lease = lease_res
            if not lease_res.get("ok"):
                overall_ok = False
                final_status = str(lease_res.get("status") or "error")
            elif overall_ok:
                final_status = str(lease_res.get("status") or "ok")

        if hb_res is None or lease_res is None or final_status not in ("stopped", "not_enrolled"):
            if cycle_rec not in history:
                history.append(cycle_rec)

        if final_status in ("stopped", "not_enrolled", "invalid_config", "auth_error") or is_stopped(config):
            if is_stopped(config) and final_status != "stopped":
                overall_ok = False
                final_status = "stopped"
            break

        if idx < total_cycles:
            delay = float(
                interval_seconds
                if interval_seconds is not None
                else (hb_res or {}).get("heartbeat_interval_sec") or DEFAULT_HEARTBEAT_INTERVAL_S
            )
            if delay > 0:
                sleeper(delay)

    return _scrub_secrets(
        {
            "ok": overall_ok,
            "dry_run": bool(dry_run),
            "status": final_status,
            "mode": norm_mode,
            "cycles_completed": len(history),
            "last_heartbeat": last_hb,
            "last_lease": last_lease,
            "cycles": history,
        }
    )


def format_heartbeat_summary(result: dict[str, Any]) -> str:
    """Format concise non-secret summary for CLI output."""
    lines = ["=== JARVIS AGENT HEARTBEAT ==="]
    status = str(result.get("status") or ("ok" if result.get("ok") else "error")).upper()
    lines.append(f"Status: {status} (ok={bool(result.get('ok'))}, mode={result.get('mode', result.get('operation', 'single'))})")
    hb = result.get("last_heartbeat") if isinstance(result.get("last_heartbeat"), dict) else (result if result.get("operation") == "heartbeat" else None)
    lease = result.get("last_lease") if isinstance(result.get("last_lease"), dict) else (result if result.get("operation") == "lease" else None)
    if hb:
        lines.append(
            f"Heartbeat: status={hb.get('status')} agent={hb.get('agent_id')} endpoint={hb.get('endpoint')}"
        )
        if not hb.get("ok") and hb.get("error"):
            lines.append(f"Heartbeat Error: {hb.get('error')}")
    if lease:
        lines.append(
            f"Lease: status={lease.get('status')} granted={bool(lease.get('lease_granted'))}"
        )
        if not lease.get("ok") and lease.get("error"):
            lines.append(f"Lease Error: {lease.get('error')}")
    if not hb and not lease and result.get("error"):
        lines.append(f"Error: {result.get('error')}")
    return "\n".join(lines)


def lease_main(argv: list[str] | None = None) -> int:
    """Entrypoint alias for `jarvis lease` polling once by default."""
    return main(["--mode", "lease", *(argv or [])])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-heartbeat",
        description="Send signed outbound agent heartbeats and poll control-plane task leases.",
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
        "--mode",
        choices=("heartbeat", "lease", "both"),
        default="both",
        help="Operation mode: heartbeat, lease, or both (default: both)",
    )
    parser.add_argument("--once", action="store_true", help="Run a single heartbeat/lease cycle")
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=1,
        help="Maximum bounded polling cycles to execute (default: 1)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Seconds between cycles when --max-cycles > 1",
    )
    parser.add_argument("--dry-run", action="store_true", help="Prepare signed payloads without network traffic")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HEARTBEAT_TIMEOUT_S,
        help="Outbound HTTPS timeout seconds (default: 15.0)",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Optional override directory holding agent identity & keypair",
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
        if args.interval is not None and float(args.interval) < 0:
            raise ValueError("--interval must be >= 0.")

        res = run_loop(
            mode=args.mode,
            max_cycles=cycles,
            interval_seconds=args.interval,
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
        print(format_heartbeat_summary(res))

    if res.get("status") == "stopped":
        return 2
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

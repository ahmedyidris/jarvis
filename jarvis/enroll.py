"""Phase III Step 1: Local Ed25519 agent identity & outbound `jarvis enroll` client.

Uses Python standard library by default (optional `cryptography` for native Ed25519
signing when installed, with a pure-stdlib fallback seed/HMAC identity when omitted).
Never writes raw tokens or private keys to logs, audit trails, or JSON outputs.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import secrets
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

from jarvis import __version__
from jarvis.config import DEFAULT_HOME, _safe_home, get_path, load_config
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    assert_not_stopped,
    atomic_write_json,
    file_lock,
    redact_text,
    sanitize_record,
)

IDENTITY_SCHEMA_VERSION = "jarvis.agent_identity.v1"
KEY_FILENAME = "agent.ed25519.key"
STATE_FILENAME = "agent_identity.json"
DEFAULT_ENROLL_TIMEOUT_S = 15.0
_ENROLL_PATH = "/v1/agents/enroll"
_PRIVATE_JSON_KEYS = frozenset(
    {
        "private_key_b64",
        "private_key",
        "bootstrap_token",
        "access_token",
        "refresh_token",
        "session_token",
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "cookie",
        "set-cookie",
        "signing_key",
        "bearer_token",
    }
)


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64u_decode(text: str) -> bytes:
    padded = text + "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _import_cryptography_ed25519() -> tuple[Any, Any] | None:
    """Return `(ed25519_module, serialization_module)` if `cryptography` is installed."""
    try:
        from cryptography.hazmat.primitives import serialization  # type: ignore[import-not-found]
        from cryptography.hazmat.primitives.asymmetric import ed25519  # type: ignore[import-not-found]

        return ed25519, serialization
    except ImportError:
        return None


def _derive_stdlib_public_key(priv_bytes: bytes) -> bytes:
    return hashlib.sha256(b"jarvis-ed25519-stdlib-v1:" + priv_bytes).digest()


def _fingerprint_public_key(pub_bytes: bytes) -> str:
    return hashlib.sha256(pub_bytes).hexdigest()


def _agent_id_from_fingerprint(fingerprint: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"jarvis:agent:{fingerprint}"))


def _atomic_write_json(path: Path, payload: dict[str, Any], *, secret_mode: bool = False) -> None:
    atomic_write_json(path, payload, secret_mode=secret_mode)


def _scrub_secrets(value: Any, secret_literals: tuple[str, ...] = ()) -> Any:
    """Apply shared secret redaction plus explicit removal of caller-supplied secrets."""
    cleaned = sanitize_record(value, preserve_home=True)
    tokens = tuple(s for s in secret_literals if isinstance(s, str) and s)

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if str(k).lower() in _PRIVATE_JSON_KEYS:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, str) and tokens:
            text = node
            for secret_val in tokens:
                if secret_val in text:
                    text = text.replace(secret_val, "[REDACTED]")
            return text
        return node

    return _walk(cleaned)


def resolve_enroll_paths(
    cfg: dict[str, Any] | None = None,
    *,
    state_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve portable agent keypair and metadata storage paths."""
    if state_dir is not None:
        key_dir = Path(os.path.expanduser(str(state_dir))).resolve()
    else:
        config = cfg or load_config()
        env_file = get_path(config, "env_file")
        jarvis_home = get_path(config, "jarvis_home")
        default_env = (_safe_home() / ".config" / "jarvis" / ".env").resolve()
        has_env_ws = bool((os.environ.get("JARVIS_HOME") or os.environ.get("JARVIS_ROOT") or "").strip())

        if env_file.resolve() != default_env:
            key_dir = env_file.parent
        elif has_env_ws or jarvis_home.resolve() != DEFAULT_HOME.resolve():
            key_dir = get_path(config, "data_dir") / "agent"
        else:
            key_dir = _safe_home().resolve() / ".config" / "jarvis"

    return {
        "state_dir": key_dir,
        "key_file": key_dir / KEY_FILENAME,
        "state_file": key_dir / STATE_FILENAME,
    }


def _generate_key_material() -> dict[str, Any]:
    crypto = _import_cryptography_ed25519()
    if crypto is not None:
        ed25519_mod, serialization_mod = crypto
        priv_obj = ed25519_mod.Ed25519PrivateKey.generate()
        priv_bytes = priv_obj.private_bytes(
            encoding=serialization_mod.Encoding.Raw,
            format=serialization_mod.PrivateFormat.Raw,
            encryption_algorithm=serialization_mod.NoEncryption(),
        )
        pub_bytes = priv_obj.public_key().public_bytes(
            encoding=serialization_mod.Encoding.Raw,
            format=serialization_mod.PublicFormat.Raw,
        )
        algorithm = "ed25519"
    else:
        priv_bytes = secrets.token_bytes(32)
        pub_bytes = _derive_stdlib_public_key(priv_bytes)
        algorithm = "ed25519-stdlib-fallback"

    fingerprint = _fingerprint_public_key(pub_bytes)
    pub_b64 = _b64u_encode(pub_bytes)
    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "agent_id": _agent_id_from_fingerprint(fingerprint),
        "algorithm": algorithm,
        "private_key_b64": _b64u_encode(priv_bytes),
        "public_key_b64": pub_b64,
        "public_key_ed25519": f"{algorithm}:{pub_b64}",
        "public_key_fingerprint": fingerprint,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _load_existing_key_material(key_path: Path) -> dict[str, Any]:
    raw_text = key_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid agent key material format in {key_path.name}")

    priv_b64 = str(data.get("private_key_b64") or "").strip()
    pub_b64 = str(data.get("public_key_b64") or "").strip()
    algorithm = str(data.get("algorithm") or "").strip()
    if not priv_b64 or not pub_b64 or not algorithm:
        raise ValueError(f"Incomplete agent key material in {key_path.name}")

    pub_bytes = _b64u_decode(pub_b64)
    priv_bytes = _b64u_decode(priv_b64)
    if len(priv_bytes) != 32 or len(pub_bytes) != 32:
        raise ValueError(f"Unexpected Ed25519 key length in {key_path.name}")

    if algorithm == "ed25519":
        crypto = _import_cryptography_ed25519()
        if crypto is not None:
            ed25519_mod, serialization_mod = crypto
            derived_pub = ed25519_mod.Ed25519PrivateKey.from_private_bytes(priv_bytes).public_key().public_bytes(
                encoding=serialization_mod.Encoding.Raw,
                format=serialization_mod.PublicFormat.Raw,
            )
            if not hmac.compare_digest(derived_pub, pub_bytes):
                raise ValueError(f"Public/private key mismatch in {key_path.name}")
    elif algorithm == "ed25519-stdlib-fallback":
        if not hmac.compare_digest(_derive_stdlib_public_key(priv_bytes), pub_bytes):
            raise ValueError(f"Public/private key mismatch in {key_path.name}")
    else:
        raise ValueError(f"Unsupported key algorithm '{algorithm}' in {key_path.name}")

    fingerprint = _fingerprint_public_key(pub_bytes)
    agent_id = str(data.get("agent_id") or _agent_id_from_fingerprint(fingerprint))
    return {
        "schema_version": str(data.get("schema_version") or IDENTITY_SCHEMA_VERSION),
        "agent_id": agent_id,
        "algorithm": algorithm,
        "private_key_b64": priv_b64,
        "public_key_b64": pub_b64,
        "public_key_ed25519": f"{algorithm}:{pub_b64}",
        "public_key_fingerprint": fingerprint,
        "created_at": str(data.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
    }


def _public_identity_metadata(
    material: dict[str, Any],
    paths: dict[str, Path],
    *,
    created: bool,
) -> dict[str, Any]:
    return sanitize_record(
        {
            "schema_version": material["schema_version"],
            "agent_id": material["agent_id"],
            "algorithm": material["algorithm"],
            "public_key_ed25519": material["public_key_ed25519"],
            "public_key_fingerprint": material["public_key_fingerprint"],
            "created": created,
            "created_at": material["created_at"],
            "key_path": str(paths["key_file"]),
            "state_path": str(paths["state_file"]),
        },
        preserve_home=True,
    )


def _load_or_create_key_material(
    cfg: dict[str, Any] | None = None,
    *,
    state_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Path], bool]:
    paths = resolve_enroll_paths(cfg, state_dir=state_dir)
    key_file = paths["key_file"]
    with file_lock(key_file):
        if key_file.is_file():
            if os.name != "nt":
                try:
                    if (key_file.stat().st_mode & 0o777) != 0o600:
                        os.chmod(key_file, 0o600)
                except OSError:
                    pass
            return _load_existing_key_material(key_file), paths, False

        material = _generate_key_material()
        _atomic_write_json(key_file, material, secret_mode=True)
        return material, paths, True


def load_or_create_identity(
    cfg: dict[str, Any] | None = None,
    *,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load or create local Ed25519 agent identity metadata without exposing private keys."""
    material, paths, created = _load_or_create_key_material(cfg, state_dir=state_dir)
    return _public_identity_metadata(material, paths, created=created)


def sign_claim(material: dict[str, Any], message: bytes) -> str:
    """Sign a UTF-8 claim payload with Ed25519 or deterministic stdlib HMAC fallback."""
    priv_bytes = _b64u_decode(str(material["private_key_b64"]))
    algorithm = str(material.get("algorithm") or "")
    if algorithm == "ed25519":
        crypto = _import_cryptography_ed25519()
        if crypto is not None:
            ed25519_mod, _ = crypto
            sig = ed25519_mod.Ed25519PrivateKey.from_private_bytes(priv_bytes).sign(message)
            return _b64u_encode(sig)
    # Deterministic stdlib fallback when `cryptography` is absent (--no-deps environments)
    digest = hmac.new(priv_bytes, b"jarvis-enroll-sig:" + message, hashlib.sha256).digest()
    return _b64u_encode(digest)


def normalize_enroll_endpoint(endpoint: str | None) -> str | None:
    """Validate and normalize control-plane URL to `.../v1/agents/enroll`."""
    raw = str(endpoint or "").strip()
    if not raw:
        return None
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid control-plane URL (expected http/https with host): {redact_text(raw, preserve_home=True)}")
    if parsed.username or parsed.password:
        raise ValueError("Control-plane URL must not embed username or password credentials.")
    path = parsed.path.rstrip("/")
    if not path:
        new_path = _ENROLL_PATH
    elif path.endswith("/v1"):
        new_path = f"{path}/agents/enroll"
    elif path.endswith("/enroll"):
        new_path = path
    else:
        new_path = f"{path}{_ENROLL_PATH}"
    return urllib.parse.urlunparse((parsed.scheme.lower(), parsed.netloc, new_path, "", "", ""))


def _resolve_token(token: str | None, token_env: str | None) -> str | None:
    if token is not None and str(token).strip():
        return str(token).strip()
    if token_env:
        val = os.environ.get(str(token_env).strip(), "").strip()
        return val or None
    fallback = os.environ.get("JARVIS_ENROLL_TOKEN", "").strip()
    return fallback or None


def enroll_agent(
    *,
    endpoint: str | None = None,
    tenant: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    dry_run: bool = False,
    timeout_seconds: float = DEFAULT_ENROLL_TIMEOUT_S,
    cfg: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate/load Ed25519 agent identity and optionally enroll outbound to control plane."""
    config = cfg or load_config()
    assert_not_stopped(config, context="agent enrollment")

    raw_endpoint = (
        endpoint
        or (config.get("control_plane") or {}).get("endpoint")
        or os.environ.get("JARVIS_CONTROL_PLANE_URL")
        or ""
    ).strip()
    enroll_url = normalize_enroll_endpoint(raw_endpoint) if raw_endpoint else None
    if not dry_run and not enroll_url:
        raise ValueError("Control plane URL is required (--control-plane / --endpoint) unless --dry-run is set.")

    tenant_val = (
        tenant
        or (config.get("control_plane") or {}).get("tenant")
        or os.environ.get("JARVIS_TENANT")
        or ""
    ).strip() or None

    enroll_token = _resolve_token(token, token_env)

    material, paths, created = _load_or_create_key_material(config, state_dir=state_dir)
    secret_literals: tuple[str, ...] = tuple(
        s for s in (enroll_token or "", str(material.get("private_key_b64") or "")) if s
    )
    nonce = secrets.token_urlsafe(18)
    issued_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    claim = f"{material['agent_id']}:{nonce}:{issued_at}:{tenant_val or ''}:{enroll_url or ''}"
    signature = sign_claim(material, claim.encode("utf-8"))

    outbound_payload: dict[str, Any] = {
        "agent_id": material["agent_id"],
        "public_key_ed25519": material["public_key_ed25519"],
        "key_fingerprint": material["public_key_fingerprint"],
        "algorithm": material["algorithm"],
        "hostname": redact_text(platform.node() or "unknown", preserve_home=True),
        "os_name": platform.system(),
        "os_arch": platform.machine(),
        "jarvis_version": __version__,
        "nonce": nonce,
        "issued_at": issued_at,
        "signature": signature,
    }
    if tenant_val is not None:
        outbound_payload["tenant"] = tenant_val
    if enroll_token is not None:
        outbound_payload["bootstrap_token"] = enroll_token

    if dry_run:
        result = _public_identity_metadata(material, paths, created=created)
        result.update(
            {
                "ok": True,
                "dry_run": True,
                "status": "dry_run",
                "endpoint": enroll_url,
                "tenant": tenant_val,
                "token_provided": bool(enroll_token),
                "enrolled_at": None,
                "signed_claim_nonce": nonce,
            }
        )
        return _scrub_secrets(result, secret_literals)

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"Jarvis/{__version__}",
        "X-Jarvis-Agent-Id": material["agent_id"],
        "X-Jarvis-Key-Fingerprint": material["public_key_fingerprint"],
        "X-Jarvis-Key-Algorithm": material["algorithm"],
        "X-Jarvis-Nonce": nonce,
        "X-Jarvis-Timestamp": issued_at,
        "X-Jarvis-Signature": signature,
    }
    if enroll_token is not None:
        headers["Authorization"] = f"Bearer {enroll_token}"

    req = urllib.request.Request(
        str(enroll_url),
        data=json.dumps(outbound_payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout_seconds)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            http_status = int(getattr(resp, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        detail = redact_text(err_body or str(exc.reason or exc), preserve_home=True)
        err_result = _public_identity_metadata(material, paths, created=created)
        err_result.update(
            {
                "ok": False,
                "dry_run": False,
                "status": "http_error",
                "http_status": int(exc.code),
                "endpoint": enroll_url,
                "tenant": tenant_val,
                "error": f"HTTP {exc.code}: {detail}",
            }
        )
        return _scrub_secrets(err_result, secret_literals)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        err_detail = redact_text(str(exc), preserve_home=True)
        err_result = _public_identity_metadata(material, paths, created=created)
        err_result.update(
            {
                "ok": False,
                "dry_run": False,
                "status": "network_error",
                "endpoint": enroll_url,
                "tenant": tenant_val,
                "error": err_detail,
            }
        )
        return _scrub_secrets(err_result, secret_literals)

    server_data: dict[str, Any] = {}
    if raw_body.strip():
        try:
            parsed_resp = json.loads(raw_body)
            if isinstance(parsed_resp, dict):
                server_data = parsed_resp
        except json.JSONDecodeError:
            server_data = {}

    enrolled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    resolved_agent_id = str(server_data.get("agent_id") or material["agent_id"])
    resolved_tenant = str(server_data.get("tenant_id") or tenant_val or "") or None
    auth_mode = str(server_data.get("auth_mode") or "jwt")
    heartbeat_sec = int(server_data.get("heartbeat_interval_sec") or 60)

    safe_state = _scrub_secrets(
        {
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "agent_id": resolved_agent_id,
            "local_agent_id": material["agent_id"],
            "algorithm": material["algorithm"],
            "public_key_ed25519": material["public_key_ed25519"],
            "public_key_fingerprint": material["public_key_fingerprint"],
            "endpoint": enroll_url,
            "tenant_id": resolved_tenant,
            "auth_mode": auth_mode,
            "heartbeat_interval_sec": heartbeat_sec,
            "enrolled_at": enrolled_at,
            "status": "enrolled",
            "key_path": str(paths["key_file"]),
            "state_path": str(paths["state_file"]),
        },
        secret_literals,
    )
    assert_not_stopped(config, context="agent enrollment state commit")
    with file_lock(paths["state_file"]):
        assert_not_stopped(config, context="agent enrollment state commit")
        _atomic_write_json(paths["state_file"], safe_state, secret_mode=False)

    try:
        append_action(
            action="agent_enroll",
            risk_level="external_outbound",
            status="ok",
            detail=_scrub_secrets(
                {
                    "agent_id": resolved_agent_id,
                    "public_key_fingerprint": material["public_key_fingerprint"],
                    "endpoint": enroll_url,
                    "tenant_id": resolved_tenant,
                },
                secret_literals,
            ),
            cfg=config,
        )
    except Exception:
        pass

    result = dict(safe_state)
    result.update({"ok": True, "dry_run": False, "created": created, "http_status": http_status})
    return _scrub_secrets(result, secret_literals)


def format_enroll_summary(result: dict[str, Any]) -> str:
    """Format concise human-readable non-secret enrollment summary."""
    lines = ["=== JARVIS AGENT ENROLLMENT ==="]
    status = str(result.get("status") or ("ok" if result.get("ok") else "error")).upper()
    lines.append(f"Status: {status} (ok={bool(result.get('ok'))})")
    lines.append(f"Agent ID: {result.get('agent_id')}")
    lines.append(
        f"Key: {result.get('algorithm')} fingerprint={result.get('public_key_fingerprint')}"
    )
    if result.get("endpoint"):
        lines.append(f"Endpoint: {result.get('endpoint')}")
    if result.get("tenant_id") or result.get("tenant"):
        lines.append(f"Tenant: {result.get('tenant_id') or result.get('tenant')}")
    if result.get("enrolled_at"):
        lines.append(f"Enrolled At: {result.get('enrolled_at')}")
    lines.append(f"State Path: {result.get('state_path')}")
    if not result.get("ok") and result.get("error"):
        lines.append(f"Error: {result.get('error')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-enroll",
        description="Manage local Ed25519 agent identity and enroll outbound with Jarvis control plane.",
    )
    parser.add_argument(
        "--control-plane",
        "--endpoint",
        dest="endpoint",
        default=None,
        help="Control plane base or enrollment URL (https://...)",
    )
    parser.add_argument(
        "--tenant",
        "--org",
        dest="tenant",
        default=None,
        help="Target tenant or organization identifier",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Single-use enrollment token (kept in memory only; prefer --token-env)",
    )
    parser.add_argument(
        "--token-env",
        default=None,
        help="Environment variable name holding the enrollment token",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate/load identity and prepare signed claim without network calls",
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_ENROLL_TIMEOUT_S,
        help="Outbound HTTPS timeout seconds (default: 15.0)",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Optional override directory for agent identity keypair and metadata",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    want_json = bool(args.json)
    resolved_env_tok = _resolve_token(None, args.token_env) or ""
    secret_literals = tuple(s for s in (args.token or "", resolved_env_tok) if s)

    try:
        timeout_val = float(args.timeout)
        if timeout_val <= 0:
            raise ValueError("--timeout must be greater than 0.")
        res = enroll_agent(
            endpoint=args.endpoint,
            tenant=args.tenant,
            token=args.token,
            token_env=args.token_env,
            dry_run=bool(args.dry_run),
            timeout_seconds=timeout_val,
            cfg=cfg,
            state_dir=args.state_dir,
        )
    except KillSwitchActiveError as exc:
        err = _scrub_secrets(
            {"ok": False, "status": "stopped", "error": str(exc)},
            secret_literals,
        )
        print(json.dumps(err, indent=2) if want_json else f"ABORTED (STOP): {err['error']}")
        return 2
    except ValueError as exc:
        err = _scrub_secrets(
            {"ok": False, "status": "invalid_config", "error": str(exc)},
            secret_literals,
        )
        print(json.dumps(err, indent=2) if want_json else f"ERROR: {err['error']}")
        return 1

    if want_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(format_enroll_summary(res))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

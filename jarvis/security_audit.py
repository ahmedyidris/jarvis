"""Read-only security self-audit, tracked secret scan, and CLI for Jarvis."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any

from jarvis.brain import load_api_key
from jarvis.config import get_path, load_config
from jarvis.safety import (
    AUDIT_GENESIS_HASH,
    compute_audit_entry_hash,
    redact_text,
    sanitize_record,
    verify_audit_chain,
)

__all__ = [
    "AUDIT_GENESIS_HASH",
    "compute_audit_entry_hash",
    "verify_audit_chain",
    "run_security_audit",
    "format_security_audit",
    "format_security_status_line",
    "main",
]

_PLACEHOLDER_MARKERS = (
    "[REDACTED]",
    "your_real_key_here",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
    "your_telegram_bot_token_here",
    "your_dashboard_token_here",
    "your_numeric_chat_id_here",
)

_TRACKED_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("telegram_bot_url", re.compile(r"https?://api\.telegram\.org/bot[^/\s\"']{10,}", re.IGNORECASE)),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}")),
    ("google_api_key", re.compile(r"\bAIza[A-Za-z0-9_-]{12,}")),
    ("openai_like_key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{16,}")),
    ("dashboard_token", re.compile(r"\bjdb_[A-Za-z0-9_-]{12,}")),
    ("telegram_token", re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE)),
)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_MAX_SCAN_BYTES = 512 * 1024


def _resolve_repo_root(cfg: dict[str, Any], repo_root: Path | None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve(strict=False)
    jhome = get_path(cfg, "jarvis_home")
    if (jhome / "jarvis").is_dir() or (jhome / "config.json").is_file():
        return jhome
    return Path(__file__).resolve().parent.parent


def _check_env_permissions(cfg: dict[str, Any]) -> dict[str, Any]:
    env_path = get_path(cfg, "env_file")
    safe_path = redact_text(str(env_path), preserve_home=True)
    if not env_path.exists():
        return {
            "name": "env_permissions",
            "status": "pass",
            "detail": f"absent ({safe_path}; no secret file on disk yet)",
            "path": safe_path,
            "present": False,
        }
    if os.name == "nt":
        return {
            "name": "env_permissions",
            "status": "pass",
            "detail": f"present ({safe_path}; Windows ACL host)",
            "path": safe_path,
            "present": True,
        }
    try:
        mode = stat.S_IMODE(env_path.stat().st_mode)
    except OSError as exc:
        return {
            "name": "env_permissions",
            "status": "fail",
            "detail": f"unable to stat env file: {redact_text(str(exc), preserve_home=True)}",
            "path": safe_path,
            "present": True,
        }
    if mode == 0o600:
        return {
            "name": "env_permissions",
            "status": "pass",
            "detail": f"mode 0600 enforced ({safe_path})",
            "path": safe_path,
            "present": True,
            "mode": "0o600",
        }
    return {
        "name": "env_permissions",
        "status": "fail",
        "detail": f"unsafe permissions {oct(mode)} on {safe_path} (expected 0o600)",
        "path": safe_path,
        "present": True,
        "mode": oct(mode),
    }


def _check_stop_file(cfg: dict[str, Any]) -> dict[str, Any]:
    stop_path = get_path(cfg, "stop_file")
    safe_path = redact_text(str(stop_path), preserve_home=True)
    try:
        if stop_path.is_symlink() and not stop_path.exists():
            return {
                "name": "stop_kill_switch",
                "status": "fail",
                "detail": f"broken symlink at STOP path ({safe_path})",
                "path": safe_path,
                "active": False,
            }
        parent = stop_path.parent
        parent_readable = parent.is_dir() and os.access(parent, os.R_OK)
        if stop_path.exists():
            # Verify STOP file itself is readable without modifying it
            stop_path.read_text(encoding="utf-8", errors="replace")[:64]
            return {
                "name": "stop_kill_switch",
                "status": "pass",
                "detail": f"ACTIVE and readable ({safe_path})",
                "path": safe_path,
                "active": True,
            }
        if not parent_readable:
            return {
                "name": "stop_kill_switch",
                "status": "fail",
                "detail": f"STOP parent directory not readable ({safe_path})",
                "path": safe_path,
                "active": False,
            }
        return {
            "name": "stop_kill_switch",
            "status": "pass",
            "detail": f"clear and readable parent ({safe_path})",
            "path": safe_path,
            "active": False,
        }
    except OSError as exc:
        return {
            "name": "stop_kill_switch",
            "status": "fail",
            "detail": f"STOP path unreadable: {redact_text(str(exc), preserve_home=True)}",
            "path": safe_path,
            "active": False,
        }


def _check_dashboard_security(cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg.get("dashboard") or {}
    host = str(dcfg.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    is_loopback = host.lower() in _LOOPBACK_HOSTS
    require_get_non_loopback = bool(dcfg.get("require_token_on_get_non_loopback", True))
    # Presence check only — never expose the token string
    token_configured = bool(load_api_key("JARVIS_DASHBOARD_TOKEN", cfg=cfg, create_template=False))

    if is_loopback:
        status = "pass" if token_configured else "warn"
        detail = (
            f"loopback bind ({host}); POST mutations require token (token_configured=True)"
            if token_configured
            else f"loopback bind ({host}), but JARVIS_DASHBOARD_TOKEN is not configured (token_configured=False); restart dashboard to initialize"
        )
        return {
            "name": "dashboard_auth",
            "status": status,
            "detail": detail,
            "host": host,
            "loopback": True,
            "require_token_on_get_non_loopback": require_get_non_loopback,
            "token_configured": token_configured,
        }

    if require_get_non_loopback and token_configured:
        return {
            "name": "dashboard_auth",
            "status": "warn",
            "detail": f"non-loopback bind ({host}) with token enforcement enabled on GET/POST",
            "host": host,
            "loopback": False,
            "require_token_on_get_non_loopback": True,
            "token_configured": True,
        }

    reasons: list[str] = []
    if not require_get_non_loopback:
        reasons.append("require_token_on_get_non_loopback=false")
    if not token_configured:
        reasons.append("JARVIS_DASHBOARD_TOKEN unset")
    return {
        "name": "dashboard_auth",
        "status": "fail",
        "detail": f"unsafe non-loopback bind ({host}): {', '.join(reasons)}",
        "host": host,
        "loopback": False,
        "require_token_on_get_non_loopback": require_get_non_loopback,
        "token_configured": token_configured,
    }


def _iter_config_doc_files(repo_root: Path) -> list[Path]:
    candidates: list[Path] = []
    git_dir = repo_root / ".git"
    if git_dir.exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if proc.returncode == 0:
                for rel in proc.stdout.splitlines():
                    rel = rel.strip()
                    if not rel or rel.startswith(("skills/", "tests/test_")) or rel == "jarvis/safety.py":
                        continue
                    is_env = rel == ".env" or rel.endswith(".env") or ".env." in Path(rel).name
                    is_doc_or_cfg = (
                        rel in ("config.json",)
                        or rel.startswith(("config/", "docs/", ".github/", "tests/fixtures/"))
                        or ("/" not in rel and rel.endswith((".md", ".txt", ".json", ".yml", ".yaml")))
                    )
                    if is_env or is_doc_or_cfg:
                        p = repo_root / rel
                        if p.is_file():
                            candidates.append(p)
                return candidates
        except (subprocess.SubprocessError, OSError):
            pass

    for root, dirs, files in os.walk(repo_root, topdown=True, followlinks=False):
        cur = Path(root)
        dirs[:] = [
            d
            for d in dirs
            if d not in (".git", "__pycache__", "logs", "data", "approvals", "skills", "venv", ".venv")
        ]
        for fname in files:
            fpath = cur / fname
            rel_parts = fpath.relative_to(repo_root).parts
            if rel_parts and rel_parts[0] == "tests" and fname.startswith("test_"):
                continue
            if fname.endswith((".json", ".md", ".yml", ".yaml", ".txt")):
                candidates.append(fpath)
    return candidates


def _check_tracked_secrets(repo_root: Path) -> dict[str, Any]:
    files = _iter_config_doc_files(repo_root)
    findings: list[dict[str, Any]] = []
    scanned = 0

    for fpath in files:
        try:
            rel = str(fpath.relative_to(repo_root))
        except ValueError:
            rel = fpath.name
        fname_lower = fpath.name.lower()
        if (fname_lower == ".env" or fname_lower.endswith(".env")) and "template" not in fname_lower and "example" not in fname_lower:
            # Fail if an actual .env secret file is tracked/scanned inside repo root
            if (repo_root / ".git").exists():
                findings.append({"file": rel, "line": 0, "rule": "tracked_env_file"})
                continue
        try:
            if fpath.stat().st_size > _MAX_SCAN_BYTES:
                continue
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for line_no, line in enumerate(content.splitlines(), 1):
            if any(marker in line for marker in _PLACEHOLDER_MARKERS):
                continue
            for rule_name, pattern in _TRACKED_SECRET_RULES:
                if pattern.search(line):
                    findings.append({"file": rel, "line": line_no, "rule": rule_name})
                    break

    if findings:
        first = findings[0]
        return {
            "name": "tracked_config_docs_secrets",
            "status": "fail",
            "detail": f"{len(findings)} potential secret finding(s), first in {first['file']}:{first['line']} ({first['rule']})",
            "files_scanned": scanned,
            "findings": findings[:20],
        }
    return {
        "name": "tracked_config_docs_secrets",
        "status": "pass",
        "detail": f"clean across {scanned} config/doc file(s)",
        "files_scanned": scanned,
        "findings": [],
    }


def _check_audit_chain(cfg: dict[str, Any]) -> dict[str, Any]:
    chain = verify_audit_chain(cfg=cfg)
    if chain["ok"]:
        return {
            "name": "audit_log_chain",
            "status": "pass",
            "detail": (
                f"{chain['status']} ({chain['hashed_entries']} hashed, "
                f"{chain['legacy_entries']} legacy entries)"
            ),
            "chain": chain,
        }
    first = chain["failures"][0] if chain["failures"] else {"line": "?", "reason": "unknown"}
    return {
        "name": "audit_log_chain",
        "status": "fail",
        "detail": f"tampered ({len(chain['failures'])} issue(s); line {first['line']}: {first['reason']})",
        "chain": chain,
    }


def run_security_audit(
    cfg: dict[str, Any] | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run read-only security self-audit checks and return structured non-secret report."""
    config = cfg or load_config()
    root = _resolve_repo_root(config, repo_root)

    checks = [
        _check_env_permissions(config),
        _check_stop_file(config),
        _check_dashboard_security(config),
        _check_tracked_secrets(root),
        _check_audit_chain(config),
    ]

    pass_count = sum(1 for c in checks if c["status"] == "pass")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    fail_count = sum(1 for c in checks if c["status"] == "fail")

    if fail_count > 0:
        overall = "fail"
    elif warn_count > 0:
        overall = "warn"
    else:
        overall = "pass"

    report = {
        "ok": fail_count == 0,
        "status": overall,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": {
            "pass": pass_count,
            "warn": warn_count,
            "fail": fail_count,
            "total": len(checks),
        },
        "audit_chain_status": checks[-1]["chain"]["status"],
        "checks": checks,
    }
    return sanitize_record(report, preserve_home=True)


def format_security_status_line(report: dict[str, Any] | None) -> str:
    """Format concise single-line `Security: ok|warn` summary for ./jarvis-status."""
    data = report or {}
    status = str(data.get("status") or "warn").lower()
    counts = data.get("counts") or {}
    chain_st = str(data.get("audit_chain_status") or "unknown")
    if status == "pass":
        return f"Security: ok ({counts.get('pass', 0)}/{counts.get('total', 0)} checks; audit={chain_st})"
    issues = int(counts.get("fail", 0)) + int(counts.get("warn", 0))
    return f"Security: warn ({issues} issue(s); fail={counts.get('fail', 0)}, warn={counts.get('warn', 0)}, audit={chain_st})"


def format_security_audit(report: dict[str, Any]) -> str:
    """Format concise pass/warn/fail human summary for ./jarvis-sec-audit."""
    counts = report.get("counts") or {}
    lines = [
        "=== JARVIS SECURITY AUDIT ===",
        (
            f"Overall: {str(report.get('status', 'unknown')).upper()} "
            f"(pass={counts.get('pass', 0)}, warn={counts.get('warn', 0)}, fail={counts.get('fail', 0)})"
        ),
    ]
    for chk in report.get("checks", []):
        lines.append(f"  [{str(chk.get('status', 'warn')).upper()}] {chk.get('name')}: {chk.get('detail')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-sec-audit",
        description="Read-only Jarvis security posture & audit-log hash-chain checker.",
    )
    parser.add_argument("--json", action="store_true", help="Output security audit report as JSON")
    args = parser.parse_args(argv)

    cfg = load_config()
    report = run_security_audit(cfg)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_security_audit(report))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

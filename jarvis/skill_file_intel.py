"""Read-only file intelligence & backup clutter diagnostics ported from jarvis-x."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from jarvis.config import get_path, get_user_home, load_config
from jarvis.safety import assert_not_stopped

_BACKUP_RE = re.compile(r"\.bak(?:[-_.0-9A-Za-z]*)?$|\.tmp$")
_SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        "venv-ai",
        ".cache",
        ".npm",
        ".rustup",
        ".cargo",
        ".pytest_cache",
    }
)
CACHE_LARGE_BYTES = 500 * 1024 * 1024
BACKUP_WARN_COUNT = 5
BACKUP_WARN_BYTES = 20 * 1024 * 1024


def _dir_size_bytes(path: Path) -> int | None:
    if not path.exists() or not os.access(path, os.R_OK | os.X_OK):
        return None
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            fp = Path(root) / name
            try:
                if fp.is_file() and not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def _scan_backups(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        return {"count": 0, "total_bytes": 0, "paths": []}
    matches: list[str] = []
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _e: None):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            if _BACKUP_RE.search(name):
                fp = Path(dirpath) / name
                try:
                    if fp.is_file() and not fp.is_symlink():
                        matches.append(str(fp))
                        total += fp.stat().st_size
                except OSError:
                    continue
    return {"count": len(matches), "total_bytes": total, "paths": matches}


def diagnose_file_intel(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Produce deterministic read-only findings from collected file intelligence."""
    findings: list[dict[str, Any]] = []
    backups = evidence.get("backups") or {}
    b_count = int(backups.get("count", 0))
    b_bytes = int(backups.get("total_bytes", 0))
    if b_count >= BACKUP_WARN_COUNT or b_bytes >= BACKUP_WARN_BYTES:
        findings.append(
            {
                "issue": "Stale backup or temporary files detected",
                "severity": "low",
                "count": b_count,
                "total_mb": round(b_bytes / (1024 * 1024), 2),
                "sample_paths": list(backups.get("paths") or [])[:10],
                "recommended_action": "Review listed backup/temp files and remove any no longer needed.",
            }
        )

    for label, info in (evidence.get("caches") or {}).items():
        sz = info.get("size_bytes")
        if isinstance(sz, int) and sz >= CACHE_LARGE_BYTES:
            findings.append(
                {
                    "issue": f"Large {label}",
                    "severity": "low",
                    "path": info.get("path"),
                    "total_mb": round(sz / (1024 * 1024), 1),
                    "recommended_action": f"Clear {label} if disk space is tight.",
                }
            )
    return findings


def collect_file_intel(
    cfg: dict[str, Any] | None = None,
    *,
    scan_root: Path | None = None,
    cache_paths: list[tuple[str, Path]] | None = None,
) -> dict[str, Any]:
    """Read-only scan of package caches and backup-file clutter under jarvis_home."""
    config = cfg or load_config()
    assert_not_stopped(config, "file_intel")

    root = Path(scan_root) if scan_root is not None else get_path(config, "jarvis_home")
    user_home = get_user_home()
    targets = cache_paths if cache_paths is not None else [
        ("pip cache", user_home / ".cache" / "pip"),
        ("npm cache", user_home / ".npm"),
    ]
    caches: dict[str, dict[str, Any]] = {}
    for label, path in targets:
        sz = _dir_size_bytes(path)
        caches[label] = {"path": str(path), "size_bytes": sz} if sz is not None else {"path": str(path), "unavailable": True}

    backups = _scan_backups(root)
    evidence = {
        "scan_root": str(root),
        "caches": caches,
        "backups": backups,
    }
    evidence["findings"] = diagnose_file_intel(evidence)
    return evidence


def tool_scan_file_intel(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """ToolRegistry handler for `scan_file_intel`."""
    return collect_file_intel(cfg)

from __future__ import annotations

import os
from typing import Any

DISK_WARN_PCT = 80.0
DISK_CRITICAL_PCT = 90.0
MEM_HIGH_PCT = 90.0


def is_instinct_enabled(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = str(source.get("INSTINCT_ENABLED", "false")).strip().lower()
    return raw in ("1", "true", "yes", "on")


def evaluate_system_metrics(
    *,
    disk_used_pct: float,
    mem_used_pct: float = 0.0,
) -> dict[str, Any]:
    disk_pct = float(disk_used_pct)
    mem_pct = float(mem_used_pct)
    findings: list[str] = []

    if disk_pct >= DISK_CRITICAL_PCT:
        findings.append("DISK_CRITICAL")
    elif disk_pct >= DISK_WARN_PCT:
        findings.append("DISK_WARN")

    if mem_pct >= MEM_HIGH_PCT:
        findings.append("MEM_HIGH")

    status = findings[0] if findings else "OK"
    return {
        "status": status,
        "findings": findings,
        "disk_used_pct": disk_pct,
        "mem_used_pct": mem_pct,
        "instinct_enabled": is_instinct_enabled(),
    }

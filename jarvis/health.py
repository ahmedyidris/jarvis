"""Jarvis health, safety inspection, RAM caps, and human-friendly status CLI.

Combines diagnostics from:
- ~/jarvis-x/code/engineer/core/scan.py & diagnose.py (read-only storage & space observations)
- ~/reference/mystic-oasis-core/crates/oasis-core/src/rules.rs (deterministic thresholds F-001..F-003)

Read-only with respect to other services: NEVER stops, kills, or modifies running Jarvis X services.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from jarvis.approvals import list_requests
from jarvis.brain import get_brain_status
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import (
    apply_process_memory_cap,
    check_ram_headroom,
    get_stop_file,
    is_stopped,
    read_recent_actions,
)

_KNOWN_SERVICE_KEYWORDS = (
    ("jarvis.watch_clips", "jarvis_watcher"),
    ("jarvis.scheduler", "jarvis_scheduler"),
    ("uvicorn", "jarvis_x_api"),
    ("tts_worker.py", "jarvis_x_tts_worker"),
    ("hermes", "hermes_agent"),
    ("ollama", "ollama"),
    ("supervisord", "supervisord"),
)


def read_disk_status(path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    min_free_disk_mb = int(cfg.get("health", {}).get("min_free_disk_mb", 1024))
    free_mb = usage.free // (1024 * 1024)
    pct_used = round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0
    status = "critical" if free_mb < min_free_disk_mb else ("warn" if pct_used >= 85.0 else "ok")
    return {
        "path": str(path),
        "total_gb": round(usage.total / (1024 ** 3), 2),
        "used_gb": round(usage.used / (1024 ** 3), 2),
        "free_gb": round(usage.free / (1024 ** 3), 2),
        "free_mb": free_mb,
        "percent_used": pct_used,
        "status": status,
    }


def _read_proc_rss_mb(pid_dir: Path) -> float:
    status_file = pid_dir / "status"
    if not status_file.is_file():
        return 0.0
    try:
        for line in status_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def inspect_running_services(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read-only inspection of ~/jarvis PID files and visible /proc services."""
    logs_dir = get_path(cfg, "logs_dir")
    managed: dict[str, Any] = {}
    for svc_name, module in (("watcher", "jarvis.watch_clips"), ("scheduler", "jarvis.scheduler")):
        pid_path = logs_dir / f"{svc_name}.pid"
        entry = {"running": False, "pid": None, "rss_mb": 0.0, "pid_file": str(pid_path)}
        if pid_path.is_file():
            raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw.isdigit():
                pid_dir = Path(f"/proc/{raw}")
                if pid_dir.is_dir():
                    try:
                        cmd = (pid_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                    except OSError:
                        cmd = ""
                    if module in cmd:
                        entry["running"] = True
                        entry["pid"] = int(raw)
                        entry["rss_mb"] = _read_proc_rss_mb(pid_dir)
        managed[svc_name] = entry

    visible_processes: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for p in proc_root.iterdir():
            if not p.name.isdigit():
                continue
            try:
                cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
            except OSError:
                continue
            if not cmd:
                continue
            for needle, label in _KNOWN_SERVICE_KEYWORDS:
                if needle in cmd:
                    visible_processes.append(
                        {
                            "pid": int(p.name),
                            "service": label,
                            "rss_mb": _read_proc_rss_mb(p),
                            "command": cmd[:140],
                        }
                    )
                    break

    return {
        "jarvis_daemons": managed,
        "visible_proc_services": sorted(visible_processes, key=lambda x: x["rss_mb"], reverse=True),
    }


def collect_health_status(
    cfg: dict[str, Any] | None = None,
    *,
    action_limit: int = 10,
    meminfo_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Collect RAM, disk, running services, recent actions, pending approvals, and safety state."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    jarvis_home = get_path(config, "jarvis_home")

    ram_info = check_ram_headroom(config, heavy_job=False, meminfo_override=meminfo_override)
    heavy_info = check_ram_headroom(config, heavy_job=True, meminfo_override=meminfo_override)
    disk_info = read_disk_status(jarvis_home, config)
    services = inspect_running_services(config)
    recent_actions = read_recent_actions(config, limit=action_limit, include_tests=True)

    pending_reqs = list_requests(get_path(config, "approvals_pending_dir"))
    approved_reqs = list_requests(get_path(config, "approvals_approved_dir"))
    pending_list = [
        {"file": p.name, "action_type": d.get("action_type"), "description": d.get("description")}
        for p, d in pending_reqs
    ]

    warnings: list[str] = []
    if is_stopped(config):
        warnings.append(f"KILL SWITCH ACTIVE ({get_stop_file(config)}) — all tasks/daemons halted.")
    if not heavy_info["ok"]:
        warnings.append(
            f"LOW RAM: {heavy_info['available_mb']} MB available < {heavy_info['threshold_mb']} MB threshold; heavy jobs paused."
        )
    if disk_info["status"] != "ok":
        warnings.append(f"DISK {disk_info['status'].upper()}: {disk_info['free_gb']} GB free ({disk_info['percent_used']}% used).")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kill_switch": {"halted": is_stopped(config), "stop_file": str(get_stop_file(config))},
        "brain": get_brain_status(config),
        "ram": {
            **ram_info["meminfo"],
            "min_free_ram_mb": ram_info["threshold_mb"],
            "heavy_job_min_available_ram_mb": heavy_info["threshold_mb"],
            "heavy_jobs_allowed": bool(heavy_info["ok"]),
            "self_rss_mb": ram_info["self_rss_mb"],
            "process_cap_mb": ram_info["process_cap_mb"],
        },
        "disk": disk_info,
        "services": services,
        "last_actions": recent_actions,
        "approvals": {
            "pending_count": len(pending_list),
            "approved_count": len(approved_reqs),
            "pending": pending_list,
        },
        "warnings": warnings,
    }


def format_status_text(report: dict[str, Any]) -> str:
    """Render a concise plain-text health dashboard for terminal users."""
    ram = report["ram"]
    disk = report["disk"]
    ks = report["kill_switch"]
    svc = report["services"]["jarvis_daemons"]
    approvals = report["approvals"]

    lines = [
        "=== JARVIS HEALTH & SAFETY STATUS ===",
        f"Kill Switch : {'HALTED (' + ks['stop_file'] + ')' if ks['halted'] else 'ACTIVE (ready)'}",
        f"Cloud Brain : {report['brain']['mode']} (primary={report['brain']['primary_model']})",
        f"RAM         : {ram['available_mb']} MB available / {ram['total_mb']} MB total (free={ram['free_mb']} MB, heavy_jobs={'ALLOWED' if ram['heavy_jobs_allowed'] else 'PAUSED <' + str(ram['heavy_job_min_available_ram_mb']) + 'MB'}, cap={ram['process_cap_mb']} MB, self_rss={ram['self_rss_mb']} MB)",
        f"Disk        : {disk['free_gb']} GB free / {disk['total_gb']} GB total ({disk['percent_used']}% used, status={disk['status']})",
        f"Daemons     : watcher={'RUNNING pid=' + str(svc['watcher']['pid']) if svc['watcher']['running'] else 'stopped'}, scheduler={'RUNNING pid=' + str(svc['scheduler']['pid']) if svc['scheduler']['running'] else 'stopped'}",
    ]
    visible = report["services"]["visible_proc_services"]
    if visible:
        lines.append("Visible Proc Services:")
        for p in visible[:8]:
            lines.append(f"  - {p['service']} (pid={p['pid']}, rss={p['rss_mb']} MB)")
    else:
        lines.append("Visible Proc Services: none in current PID namespace (host Jarvis X processes not stopped or altered)")

    lines.append(f"Approvals   : {approvals['pending_count']} pending, {approvals['approved_count']} in approved/")
    for item in approvals["pending"][:5]:
        lines.append(f"  * [{item['action_type']}] {item['file']} — {item['description']}")

    lines.append(f"Last Actions ({len(report['last_actions'])}):")
    for act in report["last_actions"][-5:]:
        lines.append(f"  - {act.get('timestamp')} [{act.get('origin')}] {act.get('action')} ({act.get('risk_level')}) -> {act.get('status')}")

    if report["warnings"]:
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis system health, safety, and RAM cap inspector")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of human text")
    parser.add_argument("--actions", type=int, default=10, help="Number of recent actions to show")
    parser.add_argument("--apply-cap", action="store_true", help="Test applying process heap memory cap")
    args = parser.parse_args(argv)

    cfg = load_config()
    cap_info = apply_process_memory_cap(cfg=cfg) if args.apply_cap else None
    report = collect_health_status(cfg, action_limit=args.actions)
    if cap_info is not None:
        report["applied_cap"] = cap_info

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_status_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

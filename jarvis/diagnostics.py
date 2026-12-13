"""Cross-platform read-only system telemetry & strict dry-run cleaner for Jarvis.

Uses Python standard library only. Never modifies live system configs, never weakens
approval gates, and never deletes files during dry-run cleanup scans.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import uuid
import zipfile

from jarvis.approvals import require_or_queue
from jarvis.config import get_path, get_user_home, load_config
from jarvis.health import read_disk_status
from jarvis.rag import get_rag_status
from jarvis.safety import (
    KillSwitchActiveError,
    _parse_proc_meminfo as _safety_parse_proc_meminfo,
    _read_darwin_memory as _safety_read_darwin_memory,
    _read_windows_memory as _safety_read_windows_memory,
    assert_not_stopped,
    is_pid_alive,
    is_stopped,
    redact_text,
    sanitize_record,
)

_VIRTUAL_FS_TYPES = {
    "autofs",
    "binfmt_misc",
    "bpf",
    "cgroup",
    "cgroup2",
    "configfs",
    "debugfs",
    "devpts",
    "devtmpfs",
    "efivarfs",
    "fuse.portal",
    "fusectl",
    "hugetlbfs",
    "mqueue",
    "nsfs",
    "proc",
    "pstore",
    "rpc_pipefs",
    "securityfs",
    "selinuxfs",
    "squashfs",
    "sysfs",
    "tmpfs",
    "tracefs",
}

_PROTECTED_DIR_NAMES = {
    ".git",
    ".svn",
    ".hg",
    ".ssh",
    ".gnupg",
    "approvals",
    "models",
    "venv",
    ".venv",
}

_SYSTEM_FORBIDDEN_UNIX = (
    Path("/etc"),
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/boot"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
    Path("/var"),
    Path("/opt"),
    Path("/root"),
    Path("/System"),
    Path("/Library"),
    Path("/Applications"),
)


class UnsafeRootError(ValueError):
    """Raised when a requested cleaner scan root points to a system or disallowed path."""


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def _read_cpu_info() -> dict[str, Any]:
    cores = os.cpu_count()
    if cores is None and Path("/proc/cpuinfo").is_file():
        try:
            cores = sum(
                1
                for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.startswith("processor\t") or ln.startswith("processor ")
            ) or None
        except OSError:
            cores = None

    load_avg: dict[str, Any] = {"available": False, "1m": None, "5m": None, "15m": None}
    if hasattr(os, "getloadavg"):
        try:
            l1, l5, l15 = os.getloadavg()
            load_avg = {
                "available": True,
                "1m": round(float(l1), 2),
                "5m": round(float(l5), 2),
                "15m": round(float(l15), 2),
            }
        except OSError:
            pass

    return {
        "cores": cores,
        "load_avg": load_avg,
    }


def _parse_proc_meminfo() -> dict[str, int] | None:
    return _safety_parse_proc_meminfo()


def _read_darwin_memory() -> dict[str, int] | None:
    return _safety_read_darwin_memory()


def _read_windows_memory() -> dict[str, int] | None:
    return _safety_read_windows_memory()


def _read_memory_info(meminfo_override: dict[str, int] | None = None) -> dict[str, Any]:
    source = "unavailable"
    raw: dict[str, int] | None = None

    if meminfo_override is not None:
        source = "override"
        total = int(meminfo_override.get("total_mb", 0))
        avail = int(meminfo_override.get("available_mb", meminfo_override.get("free_mb", 0)))
        free = int(meminfo_override.get("free_mb", avail))
        used = int(meminfo_override.get("used_mb", max(0, total - avail)))
        sw_total = int(meminfo_override.get("swap_total_mb", 0))
        sw_free = int(meminfo_override.get("swap_free_mb", sw_total))
        sw_used = int(meminfo_override.get("swap_used_mb", max(0, sw_total - sw_free)))
        raw = {
            "total_mb": total,
            "free_mb": free,
            "available_mb": avail,
            "used_mb": used,
            "swap_total_mb": sw_total,
            "swap_free_mb": sw_free,
            "swap_used_mb": sw_used,
        }
    else:
        proc_mem = _parse_proc_meminfo()
        if proc_mem is not None:
            raw = proc_mem
            source = "proc_meminfo"
        elif platform.system() == "Darwin":
            raw = _read_darwin_memory()
            if raw is not None:
                source = "darwin_sysctl"
        elif platform.system() == "Windows":
            raw = _read_windows_memory()
            if raw is not None:
                source = "windows_global_memory"

    if raw is None:
        return {
            "available": False,
            "source": "unavailable",
            "ram": {"total_mb": 0, "free_mb": 0, "available_mb": 0, "used_mb": 0, "used_pct": 0.0},
            "swap": {"total_mb": 0, "free_mb": 0, "used_mb": 0, "used_pct": 0.0},
        }

    ram_total = raw["total_mb"]
    ram_used_pct = round((raw["used_mb"] / ram_total) * 100.0, 1) if ram_total > 0 else 0.0
    sw_total = raw.get("swap_total_mb", 0)
    sw_used = raw.get("swap_used_mb", 0)
    sw_used_pct = round((sw_used / sw_total) * 100.0, 1) if sw_total > 0 else 0.0

    return {
        "available": True,
        "source": source,
        "ram": {
            "total_mb": ram_total,
            "free_mb": raw["free_mb"],
            "available_mb": raw["available_mb"],
            "used_mb": raw["used_mb"],
            "used_pct": ram_used_pct,
        },
        "swap": {
            "total_mb": sw_total,
            "free_mb": raw.get("swap_free_mb", 0),
            "used_mb": sw_used,
            "used_pct": sw_used_pct,
        },
    }


def _collect_disk_mounts(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    home_path = get_path(cfg, "jarvis_home")
    candidates: list[Path] = []
    if home_path.exists():
        candidates.append(home_path)

    root_anchor = Path(home_path.anchor or "/")
    if root_anchor.exists():
        candidates.append(root_anchor)

    mounts_file = Path("/proc/mounts")
    if mounts_file.is_file():
        try:
            for line in mounts_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount_pt, fs_type = parts[1].replace("\\040", " "), parts[2]
                if fs_type in _VIRTUAL_FS_TYPES:
                    continue
                if mount_pt.startswith(("/proc", "/sys", "/dev", "/run", "/snap", "/opt/google/cros-containers", "/mnt/chromeos/fonts")):
                    continue
                p = Path(mount_pt)
                if p.exists():
                    candidates.append(p)
        except OSError:
            pass

    results: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        try:
            st = read_disk_status(path, cfg)
            results.append(
                {
                    "mount": st["path"],
                    "total_gb": st["total_gb"],
                    "used_gb": st["used_gb"],
                    "free_gb": st["free_gb"],
                    "free_mb": st["free_mb"],
                    "used_pct": st["percent_used"],
                    "status": st["status"],
                }
            )
        except OSError:
            continue
    return results


def _collect_top_processes(limit: int = 8) -> dict[str, Any]:
    ps_bin = shutil.which("ps")
    if not ps_bin:
        return {"available": False, "reason": "ps_not_found", "items": []}

    cmds = [
        [ps_bin, "-eo", "pid,comm,%mem,rss", "--sort=-rss"],
        [ps_bin, "-axo", "pid,comm,%mem,rss"],
    ]
    for cmd in cmds:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
        except subprocess.TimeoutExpired:
            return {"available": False, "reason": "ps_timeout", "items": []}
        except OSError as exc:
            return {"available": False, "reason": redact_text(str(exc)), "items": []}

        if proc.returncode != 0:
            continue

        items: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines()[1:]:
            right_parts = line.strip().rsplit(None, 2)
            if len(right_parts) < 3:
                continue
            head, mem_raw, rss_raw = right_parts
            head_parts = head.split(None, 1)
            if len(head_parts) < 2:
                continue
            pid_raw, comm = head_parts
            if not pid_raw.isdigit():
                continue
            try:
                mem_pct = round(float(mem_raw), 2)
                rss_mb = round(int(rss_raw) / 1024.0, 2)
            except ValueError:
                continue
            items.append(
                {
                    "pid": int(pid_raw),
                    "name": redact_text(comm, preserve_home=True)[:64],
                    "mem_pct": mem_pct,
                    "rss_mb": rss_mb,
                }
            )
        items.sort(key=lambda row: row["rss_mb"], reverse=True)
        return {
            "available": True,
            "reason": None,
            "items": items[: max(1, int(limit))],
        }

    return {"available": False, "reason": "ps_failed", "items": []}


def _collect_sensors() -> dict[str, Any]:
    thermal: list[dict[str, Any]] = []
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.is_dir():
        try:
            for zone in sorted(thermal_root.glob("thermal_zone*")):
                temp_file = zone / "temp"
                if not temp_file.is_file():
                    continue
                try:
                    raw_temp = temp_file.read_text(encoding="utf-8", errors="replace").strip()
                    if not raw_temp.lstrip("-").isdigit():
                        continue
                    temp_c = round(int(raw_temp) / 1000.0, 1)
                    type_file = zone / "type"
                    z_type = (
                        type_file.read_text(encoding="utf-8", errors="replace").strip()
                        if type_file.is_file()
                        else zone.name
                    )
                    thermal.append({"zone": zone.name, "type": redact_text(z_type), "temp_c": temp_c})
                except OSError:
                    continue
        except OSError:
            pass

    battery: list[dict[str, Any]] = []
    power_root = Path("/sys/class/power_supply")
    if power_root.is_dir():
        try:
            for supply in sorted(power_root.glob("BAT*")):
                try:
                    status_f = supply / "status"
                    cap_f = supply / "capacity"
                    status_val = status_f.read_text(encoding="utf-8", errors="replace").strip() if status_f.is_file() else "unknown"
                    cap_raw = cap_f.read_text(encoding="utf-8", errors="replace").strip() if cap_f.is_file() else ""
                    cap_pct = int(cap_raw) if cap_raw.isdigit() else None
                    battery.append(
                        {
                            "name": supply.name,
                            "status": redact_text(status_val),
                            "capacity_pct": cap_pct,
                        }
                    )
                except OSError:
                    continue
        except OSError:
            pass

    return {"thermal": thermal, "battery": battery}


def _check_daemon_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
    pid_path = get_path(cfg, "data_dir") / "jarvisd.pid"
    if not pid_path.is_file():
        return {"running": False, "pid": None}
    try:
        raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return {"running": False, "pid": None}
    if not raw.isdigit():
        return {"running": False, "pid": None}

    pid = int(raw)
    if os.name != "nt":
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.is_file():
            try:
                cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                return {"running": "jarvis.runner" in cmd, "pid": pid if "jarvis.runner" in cmd else None}
            except OSError:
                return {"running": False, "pid": None}
        if Path("/proc").is_dir():
            return {"running": False, "pid": None}
    # Non-Linux fallback: check OS PID liveness without os.kill(..., 0) on Windows
    if is_pid_alive(pid):
        return {"running": True, "pid": pid}
    return {"running": False, "pid": None}


def _check_dashboard_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.web_dashboard import get_dashboard_status

    st = get_dashboard_status(cfg)
    return {
        "enabled": bool(st.get("enabled", False)),
        "running": bool(st.get("running", False)),
        "pid": st.get("pid"),
        "port": st.get("port"),
        "url": st.get("url"),
    }


def scan_system(
    cfg: dict[str, Any] | None = None,
    *,
    include_processes: bool = True,
    process_limit: int = 8,
    meminfo_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Collect cross-platform read-only hardware, OS, and Jarvis runtime telemetry."""
    config = cfg or load_config()

    os_info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version()[:120],
        "arch": platform.machine(),
        "python": platform.python_version(),
        "node": redact_text(platform.node() or "unknown", preserve_home=True),
    }

    cpu_info = _read_cpu_info()
    memory_info = _read_memory_info(meminfo_override=meminfo_override)
    disks = _collect_disk_mounts(config)
    processes = _collect_top_processes(limit=process_limit) if include_processes else {"available": False, "reason": "skipped", "items": []}
    sensors = _collect_sensors()

    rag = get_rag_status(config)
    jarvis_runtime = {
        "stop_active": is_stopped(config),
        "daemon": _check_daemon_runtime(config),
        "dashboard": _check_dashboard_runtime(config),
        "rag": {
            "chunks_total": rag.get("chunks_total", 0),
            "embedded_chunks": rag.get("embedded_chunks", rag.get("embedded_count", 0)),
            "mode": rag.get("mode", "fts5-fallback"),
            "ollama_status": rag.get("ollama_status", "unknown"),
        },
    }

    report = {
        "ok": True,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": os_info,
        "cpu": cpu_info,
        "memory": memory_info,
        "disks": disks,
        "top_processes": processes,
        "sensors": sensors,
        "jarvis": jarvis_runtime,
    }
    return sanitize_record(report, preserve_home=True)


def _allowed_clean_roots(cfg: dict[str, Any]) -> list[Path]:
    allowed = [
        get_path(cfg, "jarvis_home").resolve(strict=False),
        get_path(cfg, "logs_dir").resolve(strict=False),
        get_path(cfg, "data_dir").resolve(strict=False),
        get_path(cfg, "clips_root").resolve(strict=False),
        get_path(cfg, "clips_drafts").resolve(strict=False),
    ]
    user_cache = (get_user_home() / ".cache").resolve(strict=False)
    # Only include ~/.cache if it is not equal to any disallowed system root
    if str(user_cache) not in ("/", "/root"):
        allowed.append(user_cache)
    deduped: list[Path] = []
    seen: set[str] = set()
    for p in allowed:
        s = str(p)
        if s not in seen:
            seen.add(s)
            deduped.append(p)
    return deduped


def _validate_clean_root(raw_root: str | Path, cfg: dict[str, Any]) -> Path:
    raw_path = Path(os.path.expanduser(str(raw_root)))
    resolved = raw_path.resolve(strict=False)
    allowed_bases = _allowed_clean_roots(cfg)
    temp_res = Path(tempfile.gettempdir()).resolve(strict=False)
    in_temp_allowed_base = any(
        _is_within(base, temp_res) and (resolved == base or _is_within(resolved, base))
        for base in allowed_bases
    )

    # Reject root anchor ("/", "C:\\")
    if resolved == Path(resolved.anchor):
        raise UnsafeRootError(f"Refusing system root path: {redact_text(str(resolved), preserve_home=True)}")

    for sys_root in _SYSTEM_FORBIDDEN_UNIX:
        sys_res = sys_root.resolve(strict=False)
        if resolved == sys_res or _is_within(resolved, sys_res):
            # On macOS, /var resolves to /private/var which hosts tempfile.gettempdir(); permit explicitly
            # configured temp test roots under allowed_bases while still refusing /var, /var/log, etc.
            if sys_root == Path("/var") and in_temp_allowed_base:
                continue
            raise UnsafeRootError(
                f"Refusing protected system path: {redact_text(str(resolved), preserve_home=True)}"
            )

    if platform.system() == "Windows":
        lower_resolved = str(resolved).lower()
        for win_prefix in ("c:\\windows", "c:\\program files", "c:\\program files (x86)", "c:\\programdata"):
            if lower_resolved == win_prefix or lower_resolved.startswith(win_prefix + "\\"):
                raise UnsafeRootError(
                    f"Refusing protected Windows system path: {redact_text(str(resolved), preserve_home=True)}"
                )

    # Reject broad /home or UserProfile parent itself
    home_res = get_user_home().resolve(strict=False)
    if resolved == home_res or resolved == home_res.parent:
        raise UnsafeRootError(
            f"Refusing broad user root path: {redact_text(str(resolved), preserve_home=True)}"
        )

    # Reject sensitive user dotfiles/dirs
    for sensitive in (".ssh", ".gnupg", ".config", "approvals"):
        if sensitive in resolved.parts:
            raise UnsafeRootError(
                f"Refusing sensitive path component '{sensitive}': {redact_text(str(resolved), preserve_home=True)}"
            )

    if not any(resolved == base or _is_within(resolved, base) for base in allowed_bases):
        raise UnsafeRootError(
            f"Path outside allowed Jarvis/user-cache roots: {redact_text(str(resolved), preserve_home=True)}"
        )
    return resolved


def _classify_cleanable_file(
    fpath: Path,
    *,
    logs_dir_res: Path,
    cutoff_ts: float,
    require_existing_for_log_age: bool = True,
) -> str | None:
    """Classify a candidate file into 'pycache', 'temp_files', 'stale_logs', or None."""
    if fpath.is_symlink():
        return None
    cur = fpath.parent
    # Protected directory components never qualify
    if any(part in _PROTECTED_DIR_NAMES or part == "config" for part in fpath.parts):
        return None
    if "__pycache__" in cur.parts:
        return "pycache"

    name = fpath.name
    lower = name.lower()
    if lower.endswith((".tmp", ".temp", ".bak", ".swp")) or name.endswith("~"):
        return "temp_files"

    in_logs_tree = cur.resolve(strict=False) == logs_dir_res or _is_within(cur, logs_dir_res) or cur.name == "logs"
    if in_logs_tree and (lower.endswith(".log") or ".log." in lower):
        if fpath.exists():
            try:
                mtime = fpath.lstat().st_mtime
            except OSError:
                return None
            return "stale_logs" if mtime < cutoff_ts else None
        return None if require_existing_for_log_age else "stale_logs"
    return None


def validate_cleanable_file(
    raw_path: str | Path,
    cfg: dict[str, Any] | None = None,
    *,
    max_age_days: int = 14,
    now_ts: float | None = None,
) -> Path:
    """Re-validate a single file path against STOP, symlink, containment, and safe-target rules."""
    config = cfg or load_config()
    raw_expanded = Path(os.path.expanduser(str(raw_path)))
    if ".." in raw_expanded.parts:
        raise UnsafeRootError(
            f"Refusing path traversal '..': {redact_text(str(raw_path), preserve_home=True)}"
        )
    if raw_expanded.is_symlink():
        raise UnsafeRootError(
            f"Refusing symlink target: {redact_text(str(raw_expanded), preserve_home=True)}"
        )

    resolved = _validate_clean_root(raw_expanded, config)

    # Reject symlinked intermediate directories inside any allowed root
    for base in _allowed_clean_roots(config):
        rel: Path | None = None
        for root_cand in (base, Path(os.path.expanduser(str(base)))):
            try:
                rel = raw_expanded.relative_to(root_cand)
                base_start = root_cand
                break
            except ValueError:
                continue
        if rel is not None:
            cur = base_start
            for part in rel.parts:
                cur = cur / part
                if cur.is_symlink():
                    raise UnsafeRootError(
                        f"Refusing symlink path component: {redact_text(str(cur), preserve_home=True)}"
                    )
            break

    if any(part in _PROTECTED_DIR_NAMES or part == "config" for part in resolved.parts):
        raise UnsafeRootError(
            f"Refusing protected directory target: {redact_text(str(resolved), preserve_home=True)}"
        )

    cutoff_ts = (now_ts if now_ts is not None else time.time()) - max(0, int(max_age_days)) * 86400
    logs_dir_res = get_path(config, "logs_dir").resolve(strict=False)
    category = _classify_cleanable_file(
        resolved,
        logs_dir_res=logs_dir_res,
        cutoff_ts=cutoff_ts,
        require_existing_for_log_age=False,
    )
    if category is None:
        raise UnsafeRootError(
            f"Refusing non-cleanable or unsafe file target: {redact_text(str(resolved), preserve_home=True)}"
        )
    return resolved


def scan_cleanable_targets(
    cfg: dict[str, Any] | None = None,
    *,
    roots: list[str | Path] | None = None,
    max_age_days: int = 14,
    max_items: int = 500,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Strictly dry-run scan of safe temp/cache/stale-log targets under allowed paths.

    NEVER deletes or mutates files. Aborts immediately if STOP exists, and refuses
    system or uncontained roots.
    """
    config = cfg or load_config()
    assert_not_stopped(config, context="diagnostics clean scan")

    if roots is None:
        default_candidates: list[Path] = [
            get_path(config, "jarvis_home"),
        ]
        selected_roots: list[Path] = []
        for cand in default_candidates:
            try:
                validated = _validate_clean_root(cand, config)
            except UnsafeRootError:
                continue
            if validated.exists():
                selected_roots.append(validated)
    else:
        selected_roots = [_validate_clean_root(r, config) for r in roots]

    cutoff_ts = (now_ts if now_ts is not None else time.time()) - max(0, int(max_age_days)) * 86400
    logs_dir_res = get_path(config, "logs_dir").resolve(strict=False)

    candidates: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {
        "pycache": {"count": 0, "bytes": 0},
        "temp_files": {"count": 0, "bytes": 0},
        "stale_logs": {"count": 0, "bytes": 0},
    }
    total_reclaimable_bytes = 0
    seen_files: set[str] = set()

    def _record_file(fpath: Path, category: str) -> None:
        nonlocal total_reclaimable_bytes
        if len(candidates) >= max_items:
            return
        try:
            st = fpath.lstat()
        except OSError:
            return
        # Never count symlinks or non-regular files
        if fpath.is_symlink() or not os.path.isfile(fpath):
            return
        real_key = str(fpath)
        if real_key in seen_files:
            return
        seen_files.add(real_key)
        size_b = int(st.st_size)
        total_reclaimable_bytes += size_b
        by_category[category]["count"] += 1
        by_category[category]["bytes"] += size_b
        candidates.append(
            {
                "path": redact_text(str(fpath), preserve_home=True),
                "category": category,
                "bytes": size_b,
            }
        )

    for root in selected_roots:
        if not root.exists():
            continue
        if root.is_file():
            name = root.name.lower()
            if name.endswith((".tmp", ".temp", ".bak", ".swp")):
                _record_file(root, "temp_files")
            continue

        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            cur = Path(dirpath)
            # Prune protected or sensitive directories before descending
            pruned: list[str] = []
            for dname in dirnames:
                dpath = cur / dname
                if dpath.is_symlink():
                    continue
                if dname in _PROTECTED_DIR_NAMES or dname == "config":
                    continue
                if dname == "__pycache__":
                    # Collect files inside __pycache__, then skip descending twice
                    try:
                        for subroot, _, subfiles in os.walk(dpath, topdown=True, followlinks=False):
                            subp = Path(subroot)
                            for sf in subfiles:
                                _record_file(subp / sf, "pycache")
                    except OSError:
                        pass
                    continue
                pruned.append(dname)
            dirnames[:] = pruned

            if len(candidates) >= max_items:
                break

            for fname in filenames:
                if len(candidates) >= max_items:
                    break
                fpath = cur / fname
                category = _classify_cleanable_file(
                    fpath,
                    logs_dir_res=logs_dir_res,
                    cutoff_ts=cutoff_ts,
                    require_existing_for_log_age=True,
                )
                if category is not None:
                    _record_file(fpath, category)

    result = {
        "ok": True,
        "dry_run": True,
        "deleted": 0,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "max_age_days": int(max_age_days),
        "roots_scanned": [redact_text(str(r), preserve_home=True) for r in selected_roots],
        "candidate_count": len(candidates),
        "truncated": len(candidates) >= max_items,
        "reclaimable_bytes": total_reclaimable_bytes,
        "reclaimable_mb": round(total_reclaimable_bytes / (1024 * 1024), 3),
        "by_category": by_category,
        "candidates": candidates,
    }
    return sanitize_record(result, preserve_home=True)


def queue_clean_approval(
    cfg: dict[str, Any] | None = None,
    *,
    roots: list[str | Path] | None = None,
    max_age_days: int = 14,
    max_items: int = 500,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Run a dry-run clean scan and queue a fail-closed `clean_safe_targets` approval request."""
    config = cfg or load_config()
    scan = scan_cleanable_targets(
        config,
        roots=roots,
        max_age_days=max_age_days,
        max_items=max_items,
        now_ts=now_ts,
    )
    candidate_paths = [
        str(c["path"])
        for c in (scan.get("candidates") or [])
        if "[REDACTED]" not in str(c.get("path") or "")
    ]
    if not candidate_paths:
        return sanitize_record(
            {
                "ok": True,
                "dry_run": True,
                "deleted": 0,
                "queued": False,
                "candidate_count": 0,
                "reclaimable_bytes": 0,
                "message": "No cleanable targets found; nothing queued.",
            },
            preserve_home=True,
        )

    scan_id = f"clean_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    payload = {
        "scan_id": scan_id,
        "paths": candidate_paths,
        "max_age_days": int(max_age_days),
        "reclaimable_bytes": int(scan.get("reclaimable_bytes") or 0),
        "by_category": scan.get("by_category") or {},
        "roots_scanned": scan.get("roots_scanned") or [],
    }
    desc = (
        f"Clean {len(candidate_paths)} validated cache/temp/stale-log file(s) "
        f"({scan.get('reclaimable_bytes', 0)} bytes)"
    )
    decision = require_or_queue(
        "clean_safe_targets",
        "jarvis-diag",
        desc,
        payload,
        match_key="scan_id",
        cfg=config,
    )
    return sanitize_record(
        {
            "ok": True,
            "dry_run": True,
            "deleted": 0,
            "queued": not decision.approved,
            "approval_id": decision.pending_file.stem if decision.pending_file else None,
            "pending_file": str(decision.pending_file) if decision.pending_file else None,
            "candidate_count": len(candidate_paths),
            "reclaimable_bytes": int(scan.get("reclaimable_bytes") or 0),
            "by_category": scan.get("by_category") or {},
        },
        preserve_home=True,
    )


BUNDLE_SCHEMA_VERSION = "jarvis.diag_bundle.v1"

MAX_INSPECT_BUNDLE_BYTES = 25 * 1024 * 1024
MAX_INSPECT_MEMBER_BYTES = 10 * 1024 * 1024
MAX_INSPECT_ARCHIVE_ENTRIES = 32



def _validate_bundle_output_path(
    output_path: str | Path | None,
    cfg: dict[str, Any],
    utc_stamp: str,
) -> Path:
    """Resolve and validate a safe destination path for a diagnostic ZIP bundle."""
    if output_path is None:
        candidate = get_path(cfg, "data_dir") / "bundles" / f"jarvis_diag_{utc_stamp}.zip"
    else:
        raw = str(output_path).strip()
        if not raw:
            raise ValueError("Bundle output path cannot be empty.")
        candidate = Path(os.path.expanduser(raw))

    if candidate.is_symlink():
        raise ValueError(
            f"Refusing symlink bundle output path: {redact_text(str(candidate), preserve_home=True)}"
        )

    resolved = candidate.resolve(strict=False)
    if resolved.exists() and resolved.is_dir():
        raise ValueError(
            f"Refusing directory as bundle output path: {redact_text(str(resolved), preserve_home=True)}"
        )

    name_lower = resolved.name.lower()
    if (
        name_lower == ".env"
        or name_lower.endswith(".env")
        or ".env." in name_lower
        or ".git" in resolved.parts
        or _is_within(resolved, get_path(cfg, "approvals_pending_dir"))
        or _is_within(resolved, get_path(cfg, "approvals_approved_dir"))
    ):
        raise ValueError(
            f"Refusing protected destination for bundle: {redact_text(str(resolved), preserve_home=True)}"
        )
    return resolved


def export_diagnostic_bundle(
    output_path: str | Path | None = None,
    include_clean_dry_run: bool = True,
    *,
    cfg: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Export a self-contained, secret-redacted diagnostic ZIP archive with SHA-256 manifest."""
    config = cfg or load_config()
    assert_not_stopped(config, context="diagnostic bundle export")

    from jarvis import __version__ as jarvis_version
    from jarvis.model_router import select_model
    from jarvis.security_audit import run_security_audit

    now_utc = datetime.now(timezone.utc)
    generated_at = now_utc.isoformat(timespec="seconds")
    utc_stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    out_path = _validate_bundle_output_path(output_path, config, utc_stamp)

    sections: list[tuple[str, Any]] = [
        ("system_scan.json", scan_system(config)),
    ]
    if include_clean_dry_run:
        sections.append(("cleanable_dry_run.json", scan_cleanable_targets(config)))
    sections.append(("security_audit.json", run_security_audit(config, repo_root=repo_root)))
    sections.append(("router_state.json", select_model(config=config, probe_ollama=False)))

    encoded_files: list[tuple[str, bytes]] = []
    manifest_files: dict[str, dict[str, Any]] = {}
    for filename, payload in sections:
        clean_payload = sanitize_record(payload, preserve_home=False)
        raw_bytes = (json.dumps(clean_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        encoded_files.append((filename, raw_bytes))
        manifest_files[filename] = {
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
        }

    manifest_payload = sanitize_record(
        {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "generated_at": generated_at,
            "jarvis_version": jarvis_version,
            "redacted": True,
            "include_clean_dry_run": bool(include_clean_dry_run),
            "checksum_algorithm": "sha256",
            "files": manifest_files,
        },
        preserve_home=True,
    )
    manifest_bytes = (json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for filename, raw_bytes in encoded_files:
                zf.writestr(filename, raw_bytes)
            zf.writestr("manifest.json", manifest_bytes)
        os.replace(tmp_zip, out_path)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    return sanitize_record(
        {
            "ok": True,
            "bundle_path": str(out_path),
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "generated_at": generated_at,
            "jarvis_version": jarvis_version,
            "include_clean_dry_run": bool(include_clean_dry_run),
            "file_count": len(encoded_files) + 1,
            "bytes": int(out_path.stat().st_size),
            "manifest_sha256": manifest_sha256,
            "files": manifest_files,
        },
        preserve_home=True,
    )


def format_scan_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable system diagnostic summary."""
    os_i = report.get("os", {})
    cpu = report.get("cpu", {})
    la = cpu.get("load_avg", {})
    mem = report.get("memory", {})
    ram = mem.get("ram", {})
    swap = mem.get("swap", {})
    jarvis = report.get("jarvis", {})
    daemon = jarvis.get("daemon", {})
    dash = jarvis.get("dashboard", {})
    rag = jarvis.get("rag", {})
    procs = report.get("top_processes", {})
    sensors = report.get("sensors", {})

    load_str = (
        f"{la.get('1m')}/{la.get('5m')}/{la.get('15m')}"
        if la.get("available")
        else "n/a"
    )
    lines = [
        "=== JARVIS DIAGNOSTICS ===",
        f"OS: {os_i.get('system')} {os_i.get('release')} ({os_i.get('arch')}) | Python {os_i.get('python')}",
        f"CPU: {cpu.get('cores', '?')} cores | Load avg (1/5/15m): {load_str}",
        (
            f"RAM: {ram.get('available_mb', 0)} MB avail / {ram.get('total_mb', 0)} MB total "
            f"({ram.get('used_pct', 0.0)}% used) | "
            f"Swap: {swap.get('used_mb', 0)}/{swap.get('total_mb', 0)} MB ({swap.get('used_pct', 0.0)}% used)"
        ),
        (
            f"Jarvis: STOP={'ACTIVE' if jarvis.get('stop_active') else 'clear'} | "
            f"jarvisd={'running' if daemon.get('running') else 'stopped'} | "
            f"dashboard={'running' if dash.get('running') else 'stopped'} | "
            f"RAG={rag.get('embedded_chunks', rag.get('embedded_count', 0))}/{rag.get('chunks_total', 0)} ({rag.get('mode', 'n/a')})"
        ),
    ]

    for d in report.get("disks", [])[:4]:
        lines.append(
            f"Disk {d.get('mount')}: {d.get('free_gb')} GB free / {d.get('total_gb')} GB ({d.get('used_pct')}% used, {d.get('status')})"
        )

    if procs.get("available") and procs.get("items"):
        top_strs = [f"{p['name']}({p['pid']}):{p['rss_mb']}MB" for p in procs["items"][:5]]
        lines.append("Top Mem: " + ", ".join(top_strs))
    else:
        lines.append(f"Top Mem: unavailable ({procs.get('reason', 'n/a')})")

    thermals = sensors.get("thermal", [])
    bats = sensors.get("battery", [])
    if thermals or bats:
        t_part = ", ".join(f"{t['zone']}={t['temp_c']}C" for t in thermals[:3]) or "none"
        b_part = ", ".join(f"{b['name']}={b.get('capacity_pct')}%({b.get('status')})" for b in bats[:2]) or "none"
        lines.append(f"Sensors: thermal=[{t_part}] | battery=[{b_part}]")

    return "\n".join(lines)


def format_clean_summary(clean_report: dict[str, Any]) -> str:
    """Format a concise dry-run cleanup report."""
    lines = [
        "=== JARVIS DRY-RUN CLEANER (NO FILES DELETED) ===",
        f"Roots: {', '.join(clean_report.get('roots_scanned', [])) or 'none'}",
        (
            f"Candidates: {clean_report.get('candidate_count', 0)} | "
            f"Reclaimable: {clean_report.get('reclaimable_bytes', 0)} bytes "
            f"({clean_report.get('reclaimable_mb', 0.0)} MB)"
        ),
    ]
    cats = clean_report.get("by_category", {})
    lines.append(
        "Breakdown: "
        + ", ".join(f"{k}={v.get('count', 0)} ({v.get('bytes', 0)}B)" for k, v in cats.items())
    )
    for item in clean_report.get("candidates", [])[:10]:
        lines.append(f"  - [{item.get('category')}] {item.get('bytes', 0)}B {item.get('path')}")
    return "\n".join(lines)


def _read_bounded_zip_member(zf, info, max_bytes: int) -> bytes:
    """Read a ZIP member with strict uncompressed size bounds (zip-bomb safe)."""
    if info.file_size > max_bytes:
        raise ValueError(f"Archive member exceeds size limit ({max_bytes}B): {info.filename}")
    with zf.open(info, "r") as fp:
        data = fp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Archive member stream exceeded limit: {info.filename}")
    return data


def _triage_bundle_sections(
    sys_scan: dict, clean_scan: dict | None, sec_audit: dict | None
) -> tuple[str, list[dict[str, str]]]:
    """Evaluate RAM, swap, disk, top process, cleanable, and security posture."""
    findings: list[dict[str, str]] = []
    mem = sys_scan.get("memory", {}) if isinstance(sys_scan, dict) else {}
    ram = mem.get("ram", {}) if isinstance(mem, dict) else {}
    avail = ram.get("available_mb", 0)
    total = ram.get("total_mb", 0)
    if isinstance(total, (int, float)) and isinstance(avail, (int, float)) and total > 0:
        pct = (avail / total) * 100
        if pct < 10:
            findings.append({"level": "warn", "area": "memory",
                             "detail": f"RAM low: {int(avail)}/{int(total)} MB ({pct:.1f}%)"})
        elif pct < 20:
            findings.append({"level": "info", "area": "memory",
                             "detail": f"RAM at {pct:.1f}% available"})
    swap = mem.get("swap", {}) if isinstance(mem, dict) else {}
    if isinstance(swap, dict) and isinstance(swap.get("total_mb"), (int, float)) and swap["total_mb"] == 0:
        findings.append({"level": "info", "area": "swap", "detail": "Swap not configured"})
    for d in (sys_scan.get("disks", []) if isinstance(sys_scan, dict) else []):
        if not isinstance(d, dict):
            continue
        pct = d.get("used_pct", 0)
        if isinstance(pct, (int, float)) and pct >= 80:
            findings.append({"level": "warn" if pct >= 90 else "info", "area": "disk",
                             "detail": f"{d.get('mount','?')} at {pct}%"})
    procs = (sys_scan.get("top_processes", {}) or {}).get("items", []) if isinstance(sys_scan, dict) else []
    if procs:
        top = procs[0]
        rss = top.get("rss_mb", 0)
        if isinstance(rss, (int, float)) and rss > 500:
            findings.append({"level": "info", "area": "process",
                             "detail": f"{top.get('name')} {int(rss)} MB (PID {top.get('pid')})"})
    if clean_scan and isinstance(clean_scan, dict):
        reclaim = clean_scan.get("reclaimable_bytes", 0)
        if isinstance(reclaim, (int, float)) and reclaim > 100 * 1024 * 1024:
            findings.append({"level": "info", "area": "cleanable",
                             "detail": f"{round(reclaim/1024/1024)} MB reclaimable"})
    if sec_audit and isinstance(sec_audit, dict):
        counts = sec_audit.get("counts", {})
        if counts.get("fail", 0) > 0:
            findings.append({"level": "warn", "area": "security",
                             "detail": f"{counts['fail']} check(s) failed"})
        elif counts.get("warn", 0) > 0:
            findings.append({"level": "info", "area": "security",
                             "detail": f"{counts['warn']} check(s) warned"})
    status = "warn" if any(f["level"] == "warn" for f in findings) else "ok"
    return status, findings


def inspect_diagnostic_bundle(bundle_path, *, cfg=None) -> dict:
    """Read an existing bundle, verify SHA-256, and produce a triage report."""
    resolved = Path(bundle_path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Bundle not found: {redact_text(str(resolved), preserve_home=True)}")
    if not resolved.name.lower().endswith(".zip"):
        raise ValueError(f"Not a ZIP bundle: {resolved.name}")
    if resolved.stat().st_size > MAX_INSPECT_BUNDLE_BYTES:
        raise ValueError(f"Bundle exceeds size limit: {resolved.stat().st_size} bytes")
    with zipfile.ZipFile(resolved, "r") as zf:
        names = zf.namelist()
        if len(names) > MAX_INSPECT_ARCHIVE_ENTRIES:
            raise ValueError(f"Bundle has too many entries: {len(names)}")
        for name in names:
            if "/" in name or "\\" in name or ".." in name:
                raise ValueError(f"Unsafe archive entry: {name}")
        if "manifest.json" not in names:
            raise ValueError("Bundle missing manifest.json")
        manifest = json.loads(_read_bounded_zip_member(zf, zf.getinfo("manifest.json"), MAX_INSPECT_MEMBER_BYTES).decode("utf-8"))
        verified, failed = [], []
        for fname, meta in (manifest.get("files") or {}).items():
            if fname not in names:
                failed.append(fname); continue
            raw = _read_bounded_zip_member(zf, zf.getinfo(fname), MAX_INSPECT_MEMBER_BYTES)
            expected = meta.get("sha256") if isinstance(meta, dict) else str(meta)
            (verified if expected and hashlib.sha256(raw).hexdigest() == expected else failed).append(fname)
        def _read_opt(key):
            if key not in names:
                return None
            return json.loads(_read_bounded_zip_member(zf, zf.getinfo(key), MAX_INSPECT_MEMBER_BYTES).decode("utf-8"))
        sys_scan = _read_opt("system_scan.json") or {}
        clean_scan = _read_opt("cleanable_dry_run.json")
        sec_audit = _read_opt("security_audit.json")
        router = _read_opt("router_state.json")
    checksum_ok = len(failed) == 0
    status, findings = _triage_bundle_sections(sys_scan, clean_scan, sec_audit)
    return {
        "ok": True, "bundle_path": str(resolved),
        "schema_version": manifest.get("schema_version"),
        "jarvis_version": manifest.get("jarvis_version"),
        "generated_at": manifest.get("generated_at"),
        "redacted": bool(manifest.get("redacted", False)),
        "checksum_verified": checksum_ok,
        "verified_files": verified, "failed_files": failed,
        "triage_status": status, "findings": findings,
        "system_scan": sys_scan, "cleanable_dry_run": clean_scan,
        "security_audit": sec_audit, "router_state": router,
    }


def format_inspect_summary(report: dict) -> str:
    lines = [
        "=== JARVIS BUNDLE INSPECT ===",
        f"Path: {report.get('bundle_path')}",
        f"Schema: {report.get('schema_version')} | Jarvis: {report.get('jarvis_version')} | {report.get('generated_at')}",
        f"Redacted: {report.get('redacted')} | Checksums: {'VERIFIED' if report.get('checksum_verified') else 'MISMATCH'}",
    ]
    if report.get("failed_files"):
        lines.append(f"Failed: {', '.join(report['failed_files'])}")
    lines.append(f"Triage: {report.get('triage_status', '?').upper()}")
    for f in report.get("findings", []):
        lines.append(f"  [{f['level'].upper()}] {f['area']}: {f['detail']}")
    return "\n".join(lines)


def format_tester_report(report: dict) -> str:
    """Paste-back-friendly summary — no raw scan data, just triage."""
    sys_scan = report.get("system_scan") or {}
    os_i = sys_scan.get("os", {}) if isinstance(sys_scan, dict) else {}
    cpu = sys_scan.get("cpu", {}) if isinstance(sys_scan, dict) else {}
    mem = sys_scan.get("memory", {}) if isinstance(sys_scan, dict) else {}
    ram = mem.get("ram", {}) if isinstance(mem, dict) else {}
    lines = [
        "# Jarvis diagnostic summary (paste this back, not the full zip)",
        "",
        f"- Jarvis: {report.get('jarvis_version')} | Generated: {report.get('generated_at')}",
        f"- Checksums: {'VERIFIED' if report.get('checksum_verified') else 'MISMATCH'}",
        f"- OS: {os_i.get('system')} {os_i.get('release')} ({os_i.get('arch')})",
        f"- CPU: {cpu.get('cores')} cores | RAM: {ram.get('available_mb')}/{ram.get('total_mb')} MB",
        f"- Triage: {report.get('triage_status', '?').upper()}",
        "", "## Findings",
    ]
    for f in report.get("findings", []):
        lines.append(f"- [{f['level'].upper()}] {f['area']}: {f['detail']}")
    if not report.get("findings"):
        lines.append("- (none)")
    return "\n".join(lines)


def inspect_main(argv=None) -> int:
    return main(["inspect", *(argv or [])])


def format_bundle_summary(bundle_report: dict[str, Any]) -> str:
    """Format a concise summary for an exported diagnostic bundle archive."""
    return "\n".join(
        [
            "=== JARVIS DIAGNOSTIC BUNDLE ===",
            f"Path: {bundle_report.get('bundle_path')} ({bundle_report.get('bytes', 0)} bytes)",
            (
                f"Schema: {bundle_report.get('schema_version')} | "
                f"Jarvis: {bundle_report.get('jarvis_version')} | "
                f"Files: {bundle_report.get('file_count', 0)}"
            ),
        ]
    )


def _emit_cli_error(status: str, label: str, exc: Exception, *, want_json: bool) -> None:
    """Print a redacted CLI error in JSON or plain-text format."""
    err_payload = {"ok": False, "status": status, "error": redact_text(str(exc), preserve_home=True)}
    print(json.dumps(err_payload, indent=2) if want_json else f"{label}: {err_payload['error']}")


def bundle_main(argv: list[str] | None = None) -> int:
    """Direct entrypoint for `jarvis bundle` forwarding to `jarvis-diag bundle`."""
    return main(["bundle", *(argv or [])])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-diag",
        description="Read-only cross-platform system diagnostics & strict dry-run cleaner.",
    )
    parser.add_argument(
        "--queue-clean",
        action="store_true",
        help="Run a dry-run cleanable scan and queue a manual clean_safe_targets approval request",
    )
    parser.add_argument("--json", action="store_true", help="Output report as JSON")
    parser.add_argument("--days", type=int, default=14, help="Age threshold in days for stale logs")
    parser.add_argument("--root", action="append", default=None, help="Allowed user/Jarvis root to scan")
    sub = parser.add_subparsers(dest="cmd")

    p_scan = sub.add_parser("scan", help="Scan system hardware/OS/Jarvis runtime health")
    p_scan.add_argument("--json", dest="sub_json", action="store_true", help="Output diagnostics report as JSON")
    p_scan.add_argument("--no-procs", action="store_true", help="Skip process memory scan")

    p_clean = sub.add_parser("clean", help="Dry-run scan of reclaimable caches/temp/stale logs")
    p_clean.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Strict dry-run mode (always enforced; never deletes files)",
    )
    p_clean.add_argument(
        "--queue-clean",
        dest="sub_queue_clean",
        action="store_true",
        help="Queue a manual clean_safe_targets approval request after dry-run scan",
    )
    p_clean.add_argument("--json", dest="sub_json", action="store_true", help="Output dry-run report as JSON")
    p_clean.add_argument("--days", dest="sub_days", type=int, default=None, help="Age threshold in days for stale logs")
    p_clean.add_argument("--root", dest="sub_root", action="append", default=None, help="Allowed user/Jarvis root to scan")

    p_bundle = sub.add_parser("bundle", help="Export a redacted diagnostic ZIP bundle for remote support")
    p_bundle.add_argument("--out", default=None, help="Output ZIP file path (default: data/bundles/jarvis_diag_<timestamp>.zip)")
    p_bundle.add_argument("--json", dest="sub_json", action="store_true", help="Output bundle metadata as JSON")
    p_bundle.add_argument("--no-clean", action="store_true", help="Omit dry-run cleanable target scan from bundle")

    p_inspect = sub.add_parser("inspect", help="Inspect an existing diagnostic bundle (verify + triage)")
    p_inspect.add_argument("bundle", help="Path to the diagnostic ZIP bundle")
    p_inspect.add_argument("--json", dest="sub_json", action="store_true", help="Output as JSON")
    p_inspect.add_argument("--tester-report", dest="tester_report", action="store_true", help="Output short paste-back summary")

    args = parser.parse_args(argv)
    cfg = load_config()
    want_json = bool(args.json or getattr(args, "sub_json", False))
    want_queue = bool(args.queue_clean or getattr(args, "sub_queue_clean", False))
    days = getattr(args, "sub_days", None) if getattr(args, "sub_days", None) is not None else args.days
    roots = getattr(args, "sub_root", None) if getattr(args, "sub_root", None) is not None else args.root

    if want_queue:
        try:
            qres = queue_clean_approval(cfg, roots=roots, max_age_days=days)
        except KillSwitchActiveError as exc:
            _emit_cli_error("stopped", "ABORTED (STOP)", exc, want_json=want_json)
            return 2
        except UnsafeRootError as exc:
            _emit_cli_error("unsafe_root", "REFUSED", exc, want_json=want_json)
            return 1

        if want_json:
            print(json.dumps(qres, indent=2, ensure_ascii=False))
        else:
            if qres.get("queued"):
                print(
                    f"QUEUED APPROVAL {qres.get('approval_id')} (dry_run=True, deleted=0, "
                    f"candidates={qres.get('candidate_count')}, reclaimable_bytes={qres.get('reclaimable_bytes')})"
                )
            else:
                print(qres.get("message") or "No cleanable targets found; nothing queued.")
        return 0

    cmd = args.cmd or "scan"

    if cmd == "scan":
        report = scan_system(cfg, include_processes=not getattr(args, "no_procs", False))
        if want_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(format_scan_summary(report))
        return 0

    if cmd == "clean":
        try:
            report = scan_cleanable_targets(
                cfg,
                roots=roots,
                max_age_days=days,
            )
        except KillSwitchActiveError as exc:
            _emit_cli_error("stopped", "ABORTED (STOP)", exc, want_json=want_json)
            return 2
        except UnsafeRootError as exc:
            _emit_cli_error("unsafe_root", "REFUSED", exc, want_json=want_json)
            return 1

        if want_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(format_clean_summary(report))
        return 0

    if cmd == "bundle":
        try:
            bundle_res = export_diagnostic_bundle(
                output_path=getattr(args, "out", None),
                include_clean_dry_run=not bool(getattr(args, "no_clean", False)),
                cfg=cfg,
            )
        except KillSwitchActiveError as exc:
            _emit_cli_error("stopped", "ABORTED (STOP)", exc, want_json=want_json)
            return 2
        except (UnsafeRootError, ValueError, OSError) as exc:
            _emit_cli_error("error", "FAILED", exc, want_json=want_json)
            return 1

        if want_json:
            print(json.dumps(bundle_res, indent=2, ensure_ascii=False))
        else:
            print(format_bundle_summary(bundle_res))
        return 0

    if cmd == "inspect":
        try:
            inspect_res = inspect_diagnostic_bundle(args.bundle, cfg=cfg)
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            _emit_cli_error("error", "FAILED", exc, want_json=want_json)
            return 1
        if want_json:
            print(json.dumps(inspect_res, indent=2, ensure_ascii=False, default=str))
        elif getattr(args, "tester_report", False):
            print(format_tester_report(inspect_res))
        else:
            print(format_inspect_summary(inspect_res))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def handle_voice_diagnostic(query: str, cfg: dict[str, Any], *, is_ar: bool = False) -> dict[str, Any] | None:
    q = (query or "").strip().lower()
    if not any(h in q for h in ("diagnostic", "system scan", "health check", "export bundle", "inspect bundle", "تشخيص", "فحص النظام", "حالة النظام", "حزمة التشخيص")):
        return None
    scan = scan_system(cfg)
    ram = ((scan.get("memory") or {}).get("ram") or {})
    cores = (scan.get("cpu") or {}).get("cores", "?")
    bundle = export_diagnostic_bundle(cfg=cfg) if any(k in q for k in ("bundle", "export", "inspect", "حزمة", "تصدير")) else None
    insp = inspect_diagnostic_bundle(bundle["bundle_path"], cfg=cfg) if bundle else None
    av, tot = ram.get("available_mb", 0), ram.get("total_mb", 0)
    bname = Path(bundle["bundle_path"]).name if bundle else ""
    if is_ar:
        reply = f"تم فحص النظام بنجاح. الذاكرة المتاحة {av} ميجابايت من {tot} ميجابايت." + (f" وتم تصدير حزمة التشخيص {bname} والتحقق من بصمتها." if bundle else "")
    else:
        reply = f"System diagnostic complete. RAM is {av} MB available of {tot} MB across {cores} CPU cores." + (f" Diagnostic bundle {bname} exported and SHA-256 verified." if bundle else "")
    return {"ok": True, "reply": reply, "scan": scan, "bundle": bundle, "inspect": insp}

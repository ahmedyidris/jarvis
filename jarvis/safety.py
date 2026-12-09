"""Shared safety controls, kill switch, secret redaction, RAM caps, and append-only action log.

Reuses the proven patterns from:
- ~/jarvis-x/code/guard.js (STOP kill switch + append-only actions.jsonl with origin/actor)
- ~/reference/mystic-oasis-core/crates/oasis-core/src/lib.rs (PII & key redaction)
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX hosts
    msvcrt = None  # type: ignore[assignment]

from jarvis.config import get_path, get_user_home, load_config

SCHEMA_VERSION = "jarvis.action.v1"
AUDIT_GENESIS_HASH = "0" * 64

_SECRET_PATTERNS = (
    re.compile(r"(https?://api\.telegram\.org/bot)[^/\s]+", re.IGNORECASE),
    re.compile(r"([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^@\s/]+@", re.IGNORECASE),
    re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"gsk_[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"ghp_[A-Za-z0-9]{12,}"),
    re.compile(r"jdb_[A-Za-z0-9_-]{12,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
)
_SENSITIVE_KEY_WORDS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "groq_api_key",
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "cookie",
    "signing_key",
)

_LOCK_UNSET = object()
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.RLock] = {}
_FILE_LOCK_STATE = threading.local()
_DEFAULT_LOCK_RETRY_ATTEMPTS = 200
_DEFAULT_LOCK_RETRY_SLEEP_S = 0.05


def _get_file_thread_lock(lock_path: Path) -> threading.RLock:
    key = lock_path.resolve(strict=False)
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


def _unlock_file_handle(lock_file: Any, fcntl_mod: Any, msvcrt_mod: Any) -> None:
    if fcntl_mod is not None:
        try:
            fcntl_mod.flock(lock_file.fileno(), fcntl_mod.LOCK_UN)
        except OSError:
            pass
    elif msvcrt_mod is not None:
        try:
            lock_file.seek(0)
            msvcrt_mod.locking(lock_file.fileno(), msvcrt_mod.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def file_lock(
    path: Path,
    *,
    lock_suffix: str = ".lock",
    fcntl_mod: Any = _LOCK_UNSET,
    msvcrt_mod: Any = _LOCK_UNSET,
    retry_attempts: int = _DEFAULT_LOCK_RETRY_ATTEMPTS,
    retry_sleep: float = _DEFAULT_LOCK_RETRY_SLEEP_S,
) -> Iterator[None]:
    """Cross-platform re-entrant thread + OS lock releasing file descriptors cleanly."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(lock_suffix)
    lock_key = lock_path.resolve(strict=False)
    active_fcntl = fcntl if fcntl_mod is _LOCK_UNSET else fcntl_mod
    active_msvcrt = msvcrt if msvcrt_mod is _LOCK_UNSET else msvcrt_mod

    with _get_file_thread_lock(lock_key):
        held_counts = getattr(_FILE_LOCK_STATE, "counts", None)
        if held_counts is None:
            held_counts = {}
            _FILE_LOCK_STATE.counts = held_counts
        depth = held_counts.get(lock_key, 0)
        held_counts[lock_key] = depth + 1
        try:
            if depth > 0:
                yield
                return
            with open(lock_path, "a+b") as lock_file:
                locked = False
                try:
                    if active_fcntl is not None:
                        active_fcntl.flock(lock_file.fileno(), active_fcntl.LOCK_EX)
                        locked = True
                    elif active_msvcrt is not None:
                        lock_file.seek(0, os.SEEK_END)
                        if lock_file.tell() == 0:
                            lock_file.write(b"\0")
                            lock_file.flush()
                        nb_mode = getattr(active_msvcrt, "LK_NBLCK", getattr(active_msvcrt, "LK_LOCK", 2))
                        for _ in range(max(1, int(retry_attempts))):
                            try:
                                lock_file.seek(0)
                                active_msvcrt.locking(lock_file.fileno(), nb_mode, 1)
                                locked = True
                                break
                            except OSError:
                                time.sleep(max(0.0, float(retry_sleep)))
                        if not locked:
                            raise TimeoutError(f"Timed out waiting for file lock: {lock_path}")
                    yield
                finally:
                    if locked:
                        _unlock_file_handle(lock_file, active_fcntl, active_msvcrt)
        finally:
            remaining = held_counts.get(lock_key, 1) - 1
            if remaining <= 0:
                held_counts.pop(lock_key, None)
            else:
                held_counts[lock_key] = remaining


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    secret_mode: bool = False,
) -> None:
    """Atomically persist JSON via mkstemp + fsync + os.replace without leaking FDs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    fd_open = True
    try:
        try:
            fh = os.fdopen(fd, "wb")
            fd_open = False
            with fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd_open:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if secret_mode and os.name != "nt":
            os.chmod(tmp_path, 0o600)
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.02)
        if secret_mode and os.name != "nt":
            os.chmod(target, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class KillSwitchActiveError(RuntimeError):
    """Raised when ~/jarvis/STOP exists and blocks execution."""


class LowMemoryError(RuntimeError):
    """Raised when available system RAM drops below the safety threshold for heavy jobs."""


def get_stop_file(cfg: dict[str, Any] | None = None) -> Path:
    """Return the configured kill-switch path (defaults to ~/jarvis/STOP)."""
    config = cfg or load_config()
    return get_path(config, "stop_file")


def is_stopped(cfg: dict[str, Any] | None = None) -> bool:
    """Return True if the kill switch file exists."""
    return get_stop_file(cfg).exists()


def assert_not_stopped(cfg: dict[str, Any] | None = None, context: str = "operation") -> None:
    """Abort immediately if the kill switch file is present."""
    stop_path = get_stop_file(cfg)
    if stop_path.exists():
        raise KillSwitchActiveError(
            f"Kill switch active ({stop_path}); refusing {context}."
        )


def redact_text(text: str, *, preserve_home: bool = False) -> str:
    """Scrub API keys/tokens (and optionally home paths) from strings before logging or cloud sends."""
    cleaned = str(text)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(lambda m: f"{m.group(1)}[REDACTED]" + ("@" if pattern.pattern.endswith("@") else ""), cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    if not preserve_home:
        try:
            home_str = str(get_user_home())
            if home_str and home_str in cleaned:
                cleaned = cleaned.replace(home_str, "<home>")
        except Exception:
            pass
    return cleaned


def sanitize_record(value: Any, *, preserve_home: bool = False) -> Any:
    """Recursively sanitize dicts/lists/strings so secrets never land in logs."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(word in key_lower for word in _SENSITIVE_KEY_WORDS):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = sanitize_record(v, preserve_home=preserve_home)
        return sanitized
    if isinstance(value, list):
        return [sanitize_record(item, preserve_home=preserve_home) for item in value]
    if isinstance(value, str):
        return redact_text(value, preserve_home=preserve_home)
    return value


def _detect_origin_and_actor() -> tuple[str, str]:
    argv0 = sys.argv[0] if sys.argv else ""
    base = Path(argv0).name if argv0 else "unknown"
    is_test = (
        base.startswith("test")
        or "unittest" in sys.modules
        or "pytest" in sys.modules
        or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    )
    origin = "test" if is_test else "app"
    actor = Path(base).stem or "jarvis"
    return origin, actor


def compute_audit_entry_hash(entry: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of an audit record excluding 'entry_hash'."""
    payload = {k: v for k, v in entry.items() if k != "entry_hash"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _extract_prev_hash_from_file(fh: Any) -> str:
    fh.seek(0)
    last_line = ""
    for raw in fh:
        stripped = raw.strip()
        if stripped:
            last_line = stripped
    if not last_line:
        return AUDIT_GENESIS_HASH
    try:
        parsed = json.loads(last_line)
        if isinstance(parsed, dict) and parsed.get("entry_hash"):
            return str(parsed["entry_hash"])
    except json.JSONDecodeError:
        pass
    return hashlib.sha256(last_line.encode("utf-8")).hexdigest()


def append_action(
    *,
    action: str,
    risk_level: str,
    status: str,
    detail: Any = None,
    duration_ms: float | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Append one sanitized, SHA-256 hash-chained audit record to logs/actions.jsonl."""
    config = cfg or load_config()
    logs_dir = get_path(config, "logs_dir")
    logs_dir.mkdir(parents=True, exist_ok=True)
    actions_path = logs_dir / "actions.jsonl"
    origin, actor = _detect_origin_and_actor()

    row: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": SCHEMA_VERSION,
        "pid": os.getpid(),
        "origin": origin,
        "actor": actor,
        "action": str(action),
        "risk_level": str(risk_level),
        "status": str(status),
        "detail": sanitize_record(detail if detail is not None else {}),
    }
    if duration_ms is not None:
        row["duration_ms"] = round(float(duration_ms), 2)

    with actions_path.open("a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            row["prev_hash"] = _extract_prev_hash_from_file(fh)
            row["entry_hash"] = compute_audit_entry_hash(row)
            fh.seek(0, os.SEEK_END)
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return actions_path


def verify_audit_chain(
    actions_path: Path | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 hash chaining on actions.jsonl while allowing leading legacy lines."""
    config = cfg or load_config()
    target = Path(actions_path) if actions_path is not None else (get_path(config, "logs_dir") / "actions.jsonl")
    safe_path = redact_text(str(target), preserve_home=True)

    if not target.is_file():
        return {
            "ok": True,
            "status": "empty",
            "path": safe_path,
            "total_entries": 0,
            "hashed_entries": 0,
            "legacy_entries": 0,
            "failures": [],
        }

    total = 0
    hashed = 0
    legacy = 0
    seen_hashed = False
    expected_prev = AUDIT_GENESIS_HASH
    last_legacy_raw_hash: str | None = None
    failures: list[dict[str, Any]] = []

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    for line_no, raw in enumerate(raw_text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        total += 1
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            failures.append({"line": line_no, "reason": "invalid_json"})
            continue

        if not isinstance(entry, dict):
            failures.append({"line": line_no, "reason": "non_object_json"})
            continue

        has_prev = "prev_hash" in entry
        has_hash = "entry_hash" in entry

        if not has_prev and not has_hash:
            if seen_hashed:
                failures.append({"line": line_no, "reason": "unhashed_entry_after_chain_start"})
            else:
                legacy += 1
                last_legacy_raw_hash = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
            continue

        if has_prev != has_hash:
            seen_hashed = True
            failures.append({"line": line_no, "reason": "incomplete_hash_fields"})
            continue

        hashed += 1
        expected_link = (
            expected_prev
            if seen_hashed
            else (last_legacy_raw_hash if last_legacy_raw_hash is not None else AUDIT_GENESIS_HASH)
        )
        if str(entry.get("prev_hash") or "") != expected_link:
            failures.append({"line": line_no, "reason": "prev_hash_mismatch"})

        actual_digest = compute_audit_entry_hash(entry)
        if str(entry.get("entry_hash") or "") != actual_digest:
            failures.append({"line": line_no, "reason": "entry_hash_mismatch"})

        seen_hashed = True
        expected_prev = str(entry.get("entry_hash") or "")

    if total == 0:
        status = "empty"
    elif failures:
        status = "tampered"
    elif hashed == 0:
        status = "legacy_only"
    else:
        status = "verified"

    return {
        "ok": len(failures) == 0,
        "status": status,
        "path": safe_path,
        "total_entries": total,
        "hashed_entries": hashed,
        "legacy_entries": legacy,
        "failures": failures,
    }


def read_recent_actions(
    cfg: dict[str, Any] | None = None,
    *,
    limit: int = 10,
    include_tests: bool = True,
) -> list[dict[str, Any]]:
    """Return the most recent action records from logs/actions.jsonl."""
    config = cfg or load_config()
    actions_path = get_path(config, "logs_dir") / "actions.jsonl"
    if not actions_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in actions_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        if not include_tests and item.get("origin") == "test":
            continue
        rows.append(item)
    return rows[-max(1, int(limit)) :]


def _parse_proc_meminfo() -> dict[str, int] | None:
    """Parse Linux /proc/meminfo into MB counts (including swap)."""
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return None
    try:
        raw = meminfo_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    values_kb: dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.split(":", 1)
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        tokens = parts[1].strip().split()
        if tokens and tokens[0].isdigit():
            values_kb[key] = int(tokens[0])

    if "MemTotal" not in values_kb:
        return None
    total_mb = values_kb["MemTotal"] // 1024
    free_mb = values_kb.get("MemFree", 0) // 1024
    avail_mb = values_kb.get("MemAvailable", free_mb * 1024) // 1024
    swap_total_mb = values_kb.get("SwapTotal", 0) // 1024
    swap_free_mb = values_kb.get("SwapFree", swap_total_mb * 1024) // 1024
    return {
        "total_mb": total_mb,
        "free_mb": free_mb,
        "available_mb": avail_mb,
        "used_mb": max(0, total_mb - avail_mb),
        "swap_total_mb": swap_total_mb,
        "swap_free_mb": swap_free_mb,
        "swap_used_mb": max(0, swap_total_mb - swap_free_mb),
    }


def _read_darwin_memory() -> dict[str, int] | None:
    """Read macOS physical/available RAM via sysctl + vm_stat."""
    try:
        hw = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        if hw.returncode != 0 or not hw.stdout.strip().isdigit():
            return None
        total_mb = int(hw.stdout.strip()) // (1024 * 1024)

        vm = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        page_size = 4096
        pages_free = 0
        pages_inactive = 0
        if vm.returncode == 0:
            for ln in vm.stdout.splitlines():
                if "page size of" in ln:
                    for tok in ln.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
                elif ln.startswith("Pages free:"):
                    digits = "".join(ch for ch in ln if ch.isdigit())
                    pages_free = int(digits) if digits else 0
                elif ln.startswith("Pages inactive:"):
                    digits = "".join(ch for ch in ln if ch.isdigit())
                    pages_inactive = int(digits) if digits else 0
        free_mb = (pages_free * page_size) // (1024 * 1024)
        avail_mb = ((pages_free + pages_inactive) * page_size) // (1024 * 1024)
        effective_avail = min(total_mb, avail_mb) if avail_mb else free_mb
        return {
            "total_mb": total_mb,
            "free_mb": free_mb,
            "available_mb": effective_avail,
            "used_mb": max(0, total_mb - effective_avail),
            "swap_total_mb": 0,
            "swap_free_mb": 0,
            "swap_used_mb": 0,
        }
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _read_windows_memory() -> dict[str, int] | None:
    """Read Windows physical/available memory via GlobalMemoryStatusEx."""
    if not hasattr(ctypes, "windll"):
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        total_mb = int(stat.ullTotalPhys // (1024 * 1024))
        avail_mb = int(stat.ullAvailPhys // (1024 * 1024))
        page_total_mb = int(stat.ullTotalPageFile // (1024 * 1024))
        page_avail_mb = int(stat.ullAvailPageFile // (1024 * 1024))
        swap_total_mb = max(0, page_total_mb - total_mb)
        swap_free_mb = max(0, min(swap_total_mb, page_avail_mb))
        return {
            "total_mb": total_mb,
            "free_mb": avail_mb,
            "available_mb": avail_mb,
            "used_mb": max(0, total_mb - avail_mb),
            "swap_total_mb": swap_total_mb,
            "swap_free_mb": swap_free_mb,
            "swap_used_mb": max(0, swap_total_mb - swap_free_mb),
        }
    except Exception:
        return None


def read_meminfo() -> dict[str, int]:
    """Read total/free/available RAM in MB across Linux, macOS, and Windows."""
    raw = _parse_proc_meminfo()
    if raw is None:
        sys_name = platform.system()
        if sys_name == "Darwin":
            raw = _read_darwin_memory()
        elif sys_name == "Windows":
            raw = _read_windows_memory()
    if raw is None:
        return {"total_mb": 0, "free_mb": 0, "available_mb": 0, "used_mb": 0}
    return {
        "total_mb": raw["total_mb"],
        "free_mb": raw["free_mb"],
        "available_mb": raw["available_mb"],
        "used_mb": raw["used_mb"],
    }


def read_self_rss_mb() -> float:
    """Read current process VmRSS in MB from /proc/self/status."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    return 0.0


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_STILL_ACTIVE = 259
_WIN32_KERNEL32: Any = None


def _windows_kernel32() -> tuple[Any, bool]:
    """Return ``(kernel32_dll, use_last_error)`` cleanly for Windows and tests."""
    global _WIN32_KERNEL32
    windll = getattr(ctypes, "windll", None)
    loader_type = getattr(ctypes, "LibraryLoader", None)
    if hasattr(ctypes, "WinDLL") and loader_type is not None and isinstance(windll, loader_type):
        if _WIN32_KERNEL32 is None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
            k32.GetExitCodeProcess.restype = ctypes.c_int
            k32.CloseHandle.argtypes = (ctypes.c_void_p,)
            k32.CloseHandle.restype = ctypes.c_int
            _WIN32_KERNEL32 = k32
        return _WIN32_KERNEL32, True
    if windll is not None:
        return getattr(windll, "kernel32", None), False
    return None, False


def _is_pid_alive_windows(pid_int: int) -> bool:
    """Check Windows process liveness via Win32 OpenProcess without os.kill(..., 0)."""
    if pid_int <= 0 or pid_int > 0xFFFFFFFF:
        return False
    kernel32, use_last_error = _windows_kernel32()
    if kernel32 is None:
        return False
    try:
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            if use_last_error and hasattr(ctypes, "get_last_error"):
                err = int(ctypes.get_last_error())
            else:
                get_last_err = getattr(kernel32, "GetLastError", None)
                err = int(get_last_err()) if callable(get_last_err) else 0
            return err == _ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def is_pid_alive(pid: int | None) -> bool:
    """Return True if *pid* refers to a live OS process on POSIX or Windows.

    Never invokes ``os.kill(pid, 0)`` on Windows because Win32 maps signal 0
    to ``CTRL_C_EVENT`` and can abort active processes with KeyboardInterrupt.
    """
    if pid is None or isinstance(pid, bool):
        return False
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False

    if os.name == "nt":
        return _is_pid_alive_windows(pid_int)

    try:
        os.kill(pid_int, 0)
        return True
    except PermissionError:
        return True
    except (OSError, SystemError):
        return False


def apply_process_memory_cap(
    max_mb: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce a soft RLIMIT_DATA heap cap so Jarvis stays bounded on 14 GB / 0-swap hosts."""
    config = cfg or load_config()
    cap_mb = int(max_mb or config.get("health", {}).get("process_memory_cap_mb", 1536))
    if cap_mb <= 0:
        return {"applied": False, "reason": "disabled"}
    if resource is None or not hasattr(resource, "RLIMIT_DATA"):
        return {"applied": False, "reason": "resource_unavailable", "cap_mb": cap_mb}

    cap_bytes = cap_mb * 1024 * 1024
    try:
        d_soft, d_hard = resource.getrlimit(resource.RLIMIT_DATA)
        target_data = cap_bytes if d_hard == resource.RLIM_INFINITY else min(cap_bytes, d_hard)
        if d_soft == resource.RLIM_INFINITY or d_soft > target_data:
            resource.setrlimit(resource.RLIMIT_DATA, (target_data, d_hard))
        return {
            "applied": True,
            "limit": "RLIMIT_DATA",
            "cap_mb": round(target_data / (1024 * 1024), 1),
            "current_rss_mb": read_self_rss_mb(),
        }
    except (OSError, ValueError) as exc:
        return {"applied": False, "cap_mb": cap_mb, "error": str(exc)}


def check_ram_headroom(
    cfg: dict[str, Any] | None = None,
    *,
    heavy_job: bool = False,
    meminfo_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Check whether current MemAvailable satisfies configured safety thresholds."""
    config = cfg or load_config()
    health_cfg = config.get("health", {})
    mem = meminfo_override if meminfo_override is not None else read_meminfo()
    avail_mb = int(mem.get("available_mb", 0))
    threshold_mb = int(
        health_cfg.get("heavy_job_min_available_ram_mb", 900)
        if heavy_job
        else health_cfg.get("min_free_ram_mb", 700)
    )
    cap_mb = int(health_cfg.get("process_memory_cap_mb", 1536))
    self_rss = read_self_rss_mb()
    rss_ok = cap_mb <= 0 or self_rss <= cap_mb
    ok = (avail_mb >= threshold_mb) and rss_ok
    return {
        "ok": ok,
        "heavy_job": heavy_job,
        "available_mb": avail_mb,
        "threshold_mb": threshold_mb,
        "self_rss_mb": self_rss,
        "process_cap_mb": cap_mb,
        "rss_ok": rss_ok,
        "meminfo": mem,
    }


def require_ram_headroom(
    cfg: dict[str, Any] | None = None,
    *,
    job_name: str = "heavy_job",
    meminfo_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Raise LowMemoryError if available RAM is below floor or process RSS exceeds cap."""
    res = check_ram_headroom(cfg, heavy_job=True, meminfo_override=meminfo_override)
    if not res["rss_ok"]:
        raise LowMemoryError(
            f"Jarvis RSS ({res['self_rss_mb']} MB) exceeded cap ({res['process_cap_mb']} MB); skipping '{job_name}'."
        )
    if not res["ok"]:
        raise LowMemoryError(
            f"Available RAM ({res['available_mb']} MB) is below safe threshold "
            f"({res['threshold_mb']} MB); skipping '{job_name}'."
        )
    return res

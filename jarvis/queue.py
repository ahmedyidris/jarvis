"""Atomic JSON task queue for autonomous Jarvis execution (data/queue.json)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX hosts
    msvcrt = None  # type: ignore[assignment]
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterator, List
import uuid

from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import is_pid_alive, sanitize_record

MAX_ATTEMPTS = 3
_builtin_list = list
_builtin_next = next
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: Dict[Path, threading.RLock] = {}
_THREAD_LOCK_STATE = threading.local()
_LOCK_RETRY_ATTEMPTS = 200
_LOCK_RETRY_SLEEP_SECONDS = 0.05


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(raw: str | None) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def resolve_queue_path(
    cfg: Dict[str, Any] | None = None,
    *,
    queue_path: Path | str | None = None,
) -> Path:
    """Resolve data/queue.json path inside jarvis data_dir."""
    if queue_path is not None:
        return Path(queue_path).expanduser()
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    return get_path(config, "data_dir") / "queue.json"


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    key = lock_path.resolve(strict=False)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def _unlock_queue_handle(lock_file: Any) -> None:
    """Release POSIX flock or Windows msvcrt byte lock without raising on close."""
    if fcntl is not None:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
    elif msvcrt is not None:
        try:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def _queue_lock(path: Path) -> Iterator[None]:
    """Acquire an in-process RLock and cross-process OS lock, releasing handles cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".queue.lock")
    lock_key = lock_path.resolve(strict=False)
    with _get_thread_lock(lock_key):
        held_counts = getattr(_THREAD_LOCK_STATE, "counts", None)
        if held_counts is None:
            held_counts = {}
            _THREAD_LOCK_STATE.counts = held_counts
        depth = held_counts.get(lock_key, 0)
        held_counts[lock_key] = depth + 1
        try:
            if depth > 0:
                yield
                return
            with open(lock_path, "a+b") as lock_file:
                locked = False
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                        locked = True
                    elif msvcrt is not None:
                        lock_file.seek(0, os.SEEK_END)
                        if lock_file.tell() == 0:
                            lock_file.write(b"\0")
                            lock_file.flush()
                        nb_mode = getattr(msvcrt, "LK_NBLCK", getattr(msvcrt, "LK_LOCK", 2))
                        for _ in range(_LOCK_RETRY_ATTEMPTS):
                            try:
                                lock_file.seek(0)
                                msvcrt.locking(lock_file.fileno(), nb_mode, 1)
                                locked = True
                                break
                            except OSError:
                                time.sleep(_LOCK_RETRY_SLEEP_SECONDS)
                        if not locked:
                            raise TimeoutError(f"Timed out waiting for queue lock: {lock_path}")
                    yield
                finally:
                    if locked:
                        _unlock_queue_handle(lock_file)
        finally:
            remaining = held_counts.get(lock_key, 1) - 1
            if remaining <= 0:
                held_counts.pop(lock_key, None)
            else:
                held_counts[lock_key] = remaining


def _normalize_task(item: Dict[str, Any]) -> Dict[str, Any]:
    task = dict(item)
    text_val = task.get("text") if task.get("text") is not None else task.get("goal")
    created_val = task.get("created_at") if task.get("created_at") is not None else task.get("created")
    if text_val is not None:
        task["text"] = text_val
        task["goal"] = text_val
    if created_val is not None:
        task["created_at"] = created_val
        task["created"] = created_val
    return task


def _read_unlocked(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        raw_text = fh.read().strip()
    if not raw_text:
        return []
    data = json.loads(raw_text)
    if isinstance(data, Dict):
        items = data.get("tasks", [])
        return [_normalize_task(item) for item in items if isinstance(item, dict)] if isinstance(items, _builtin_list) else []
    if isinstance(data, _builtin_list):
        return [_normalize_task(item) for item in data if isinstance(item, dict)]
    return []


def _atomic_write_unlocked(path: Path, tasks: List[Dict[str, Any]]) -> None:
    """Write queue JSON atomically via temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(tasks, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".queue_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    fd_open = True
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
            fd_open = False
            with fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd_open:
                try:
                    os.close(fd)
                except OSError:
                    pass
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.02)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def add(
    goal: str,
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
    checkpoint: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Enqueue a new task with status='queued' atomically."""
    clean_goal = str(sanitize_record(str(goal or "").strip()))
    if not clean_goal:
        raise ValueError("Task goal must not be empty")

    path = resolve_queue_path(cfg, queue_path=queue_path)
    now = datetime.now(timezone.utc)
    stamp = now.isoformat()
    task: Dict[str, Any] = {
        "id": f"task_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}",
        "text": clean_goal,
        "goal": clean_goal,
        "status": "queued",
        "created_at": stamp,
        "created": stamp,
        "attempts": 0,
        "result": None,
    }
    if checkpoint is not None:
        task["checkpoint"] = sanitize_record(checkpoint, preserve_home=True)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        tasks.append(task)
        _atomic_write_unlocked(path, tasks)
    return dict(task)


def list(
    *,
    status: str | None = None,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> List[Dict[str, Any]]:
    """Return a copy of queue tasks, optionally filtered by status."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
    if status:
        return [dict(item) for item in tasks if item.get("status") == status]
    return [dict(item) for item in tasks]


def next(
    *,
    max_attempts: int = MAX_ATTEMPTS,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any] | None:
    """Atomically claim the next queued task once by moving it to 'running'."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        for item in tasks:
            if item.get("status") == "queued" and int(item.get("attempts", 0)) < max_attempts:
                item["status"] = "running"
                item["attempts"] = int(item.get("attempts", 0)) + 1
                item["started_at"] = _utc_now()
                item["worker_pid"] = os.getpid()
                _atomic_write_unlocked(path, tasks)
                return dict(item)
    return None


def claim(
    task_id: str,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any] | None:
    """Atomically claim a specific queued task by id without disturbing other queued tasks."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        for item in tasks:
            if (
                item.get("id") == task_id
                and item.get("status") == "queued"
                and int(item.get("attempts", 0)) < max_attempts
            ):
                item["status"] = "running"
                item["attempts"] = int(item.get("attempts", 0)) + 1
                item["started_at"] = _utc_now()
                item["worker_pid"] = os.getpid()
                _atomic_write_unlocked(path, tasks)
                return dict(item)
    return None


def _finish(
    task_id: str,
    status: str,
    result: Any = None,
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        for item in tasks:
            if item.get("id") == task_id:
                item["status"] = status
                item["result"] = sanitize_record(result)
                item["finished_at"] = _utc_now()
                item["worker_pid"] = None
                _atomic_write_unlocked(path, tasks)
                return dict(item)
    raise KeyError(f"Task {task_id!r} not found in {path}")


def complete(
    task_id: str,
    result: Any = None,
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Mark a claimed task completed atomically."""
    return _finish(task_id, "completed", result, cfg=cfg, queue_path=queue_path)


def fail(
    task_id: str,
    result: Any = None,
    *,
    status: str = "failed",
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Mark a task failed (or waiting_approval) atomically so it is never picked up again."""
    return _finish(task_id, status, result, cfg=cfg, queue_path=queue_path)


def increment_attempt(
    task_id: str,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Increment attempt count on a running task up to max_attempts."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        for item in tasks:
            if item.get("id") == task_id:
                current = int(item.get("attempts", 0))
                if current >= max_attempts:
                    raise RuntimeError(f"Task {task_id} already reached max attempts ({max_attempts})")
                item["attempts"] = current + 1
                item["updated_at"] = _utc_now()
                _atomic_write_unlocked(path, tasks)
                return dict(item)
    raise KeyError(f"Task {task_id!r} not found in {path}")


def update_progress(
    task_id: str,
    checkpoint: Dict[str, Any],
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Persist per-step checkpoint state atomically on a running task."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        for item in tasks:
            if item.get("id") == task_id:
                item["checkpoint"] = sanitize_record(checkpoint, preserve_home=True)
                item["updated_at"] = _utc_now()
                _atomic_write_unlocked(path, tasks)
                return dict(item)
    raise KeyError(f"Task {task_id!r} not found in {path}")


def _default_pid_alive(pid: int | None) -> bool:
    return is_pid_alive(pid)


def _stuck_reason(
    item: Dict[str, Any],
    *,
    now: datetime,
    stale_seconds: float,
    pid_checker: Callable[[int | None], bool],
) -> str | None:
    if item.get("status") != "running":
        return None
    raw_pid = item.get("worker_pid")
    if raw_pid is None:
        return "running task has no worker_pid (pre-crash or orphaned)"
    try:
        pid_int = int(raw_pid)
    except (TypeError, ValueError):
        return f"invalid worker_pid={raw_pid}"
    if not pid_checker(pid_int):
        return f"worker pid={pid_int} is not running"
    started = _parse_dt(item.get("started_at") or item.get("updated_at") or item.get("created_at"))
    if started is not None and (now - started).total_seconds() >= float(stale_seconds):
        age_s = int((now - started).total_seconds())
        return f"running for {age_s}s (>= {int(stale_seconds)}s)"
    return None


def find_stuck_tasks(
    tasks: List[Dict[str, Any]] | None = None,
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
    stale_seconds: float = 2700.0,
    pid_checker: Callable[[int | None], bool] | None = None,
    now_dt: datetime | None = None,
) -> List[Dict[str, Any]]:
    """Return stuck 'running' tasks (dead worker PID or age >= stale_seconds)."""
    items = tasks if tasks is not None else list(cfg=cfg, queue_path=queue_path)
    now = now_dt if now_dt is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    checker = pid_checker or _default_pid_alive
    stuck: List[Dict[str, Any]] = []
    for item in items:
        reason = _stuck_reason(item, now=now, stale_seconds=stale_seconds, pid_checker=checker)
        if reason is not None:
            stuck.append(
                {
                    "id": str(item.get("id", "")),
                    "kind": "queue_task",
                    "goal": str(item.get("text") or item.get("goal") or ""),
                    "attempts": int(item.get("attempts", 0)),
                    "reason": reason,
                }
            )
    return stuck


def recover_stuck_tasks(
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
    stale_seconds: float = 2700.0,
    max_attempts: int = MAX_ATTEMPTS,
    pid_checker: Callable[[int | None], bool] | None = None,
    now_dt: datetime | None = None,
) -> Dict[str, Any]:
    """Idempotently requeue stuck running tasks (or fail if maxed out) without touching finished tasks."""
    path = resolve_queue_path(cfg, queue_path=queue_path)
    now = now_dt if now_dt is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_iso = now.isoformat()
    checker = pid_checker or _default_pid_alive

    requeued: List[str] = []
    failed: List[str] = []
    with _queue_lock(path):
        tasks = _read_unlocked(path)
        changed = False
        for item in tasks:
            reason = _stuck_reason(item, now=now, stale_seconds=stale_seconds, pid_checker=checker)
            if reason is None:
                continue
            changed = True
            item["worker_pid"] = None
            item["recovered_at"] = now_iso
            item["recovered_reason"] = reason
            if int(item.get("attempts", 0)) < max_attempts:
                item["status"] = "queued"
                item["updated_at"] = now_iso
                requeued.append(str(item.get("id", "")))
            else:
                item["status"] = "failed"
                item["finished_at"] = now_iso
                item["result"] = sanitize_record(
                    {"error": f"Stuck running task exceeded max attempts ({max_attempts}): {reason}"}
                )
                failed.append(str(item.get("id", "")))
        if changed:
            _atomic_write_unlocked(path, tasks)
    return {"changed": changed, "requeued": requeued, "failed": failed}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Jarvis autonomous task queue (data/queue.json)")
    sub = parser.add_subparsers(dest="cmd")

    p_add = sub.add_parser("add", help="Queue a new goal")
    p_add.add_argument("goal", type=str, help="Goal description")

    p_list = sub.add_parser("list", help="List tasks")
    p_list.add_argument("--status", type=str, default=None, help="Filter by status")

    sub.add_parser("next", help="Claim next queued task")

    p_complete = sub.add_parser("complete", help="Mark task completed")
    p_complete.add_argument("task_id", type=str)
    p_complete.add_argument("--result", type=str, default="completed")

    p_done = sub.add_parser("done", help="Mark task done (completed)")
    p_done.add_argument("task_id", type=str)
    p_done.add_argument("--result", type=str, default="done")

    p_fail = sub.add_parser("fail", help="Mark task failed")
    p_fail.add_argument("task_id", type=str)
    p_fail.add_argument("--result", type=str, default="failed")

    args = parser.parse_args(argv)
    if args.cmd == "add":
        print(json.dumps(add(args.goal), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "next":
        print(json.dumps(_builtin_next(iter([next()])) if False else next(), indent=2, ensure_ascii=False))
        return 0
    if args.cmd in ("complete", "done"):
        print(json.dumps(complete(args.task_id, args.result), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "fail":
        print(json.dumps(fail(args.task_id, args.result), indent=2, ensure_ascii=False))
        return 0

    print(json.dumps(list(status=getattr(args, "status", None)), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

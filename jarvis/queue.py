"""Atomic JSON task queue for autonomous Jarvis execution (data/queue.json)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterator, List
import uuid

from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import sanitize_record

MAX_ATTEMPTS = 3
_builtin_list = list
_builtin_next = next


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


@contextmanager
def _queue_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".queue.lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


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
    raw_text = path.read_text(encoding="utf-8").strip()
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
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def add(
    goal: str,
    *,
    cfg: Dict[str, Any] | None = None,
    queue_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Enqueue a new task with status='queued' atomically."""
    clean_goal = str(sanitize_record(str(goal or "").strip()))
    if not clean_goal:
        raise ValueError("Task goal must not be empty")

    path = resolve_queue_path(cfg, queue_path=queue_path)
    now = datetime.now(timezone.utc)
    stamp = now.isoformat()
    task = {
        "id": f"task_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}",
        "text": clean_goal,
        "goal": clean_goal,
        "status": "queued",
        "created_at": stamp,
        "created": stamp,
        "attempts": 0,
        "result": None,
    }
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

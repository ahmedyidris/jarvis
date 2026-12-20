from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import threading
import jarvis.safety as _jarvis_safety

_FALLBACK_LOCKS: dict[str, threading.RLock] = {}
_FALLBACK_LOCKS_GUARD = threading.Lock()


@contextmanager
def _db_file_lock(path: Path, *, lock_suffix: str = ".db.lock") -> Iterator[None]:
    for attr in ("file_lock", "acquire_lock", "locked_file"):
        fn = getattr(_jarvis_safety, attr, None)
        if callable(fn):
            try:
                with fn(path, lock_suffix=lock_suffix):
                    yield
                return
            except TypeError:
                try:
                    with fn(path):
                        yield
                    return
                except TypeError:
                    pass
    key = str(Path(path).resolve(strict=False))
    with _FALLBACK_LOCKS_GUARD:
        rlock = _FALLBACK_LOCKS.setdefault(key, threading.RLock())
    with rlock:
        yield


def _redact_reason_text(text: str) -> str:
    for fn_name in ("redact_text", "redact_secrets", "sanitize_text"):
        fn = getattr(_jarvis_safety, fn_name, None)
        if callable(fn):
            try:
                return str(fn(text, preserve_home=True))
            except TypeError:
                return str(fn(text))
    return text

VALID_STATES = frozenset({
    "queued",
    "planning",
    "acting",
    "waiting_approval",
    "done",
    "failed",
    "abandoned",
})

TERMINAL_STATES = frozenset({"done", "failed", "abandoned"})
RESUMABLE_STATES = ("planning", "acting")

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"planning", "failed", "abandoned"}),
    "planning": frozenset({"acting", "waiting_approval", "done", "failed", "abandoned"}),
    "acting": frozenset({"planning", "waiting_approval", "done", "failed", "abandoned"}),
    "waiting_approval": frozenset({"acting", "planning", "failed", "abandoned"}),
    "done": frozenset(),
    "failed": frozenset(),
    "abandoned": frozenset(),
}

DEFAULT_STEP_BUDGET = 20
DEFAULT_WALL_CLOCK_SEC = 300.0
DEFAULT_TOOL_MAX_ATTEMPTS = 3

T = TypeVar("T")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _one_line_reason(reason: str) -> str:
    cleaned = " ".join(str(reason or "").split()).strip()
    redacted = _redact_reason_text(cleaned)
    return (redacted or "state_transition")[:240]


class TaskStateMachine:
    def __init__(self, db_path: Path | str = Path("data/tasks.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _locked_conn(self) -> Iterator[sqlite3.Connection]:
        with _db_file_lock(self.db_path, lock_suffix=".db.lock"):
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=10000;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._locked_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    state TEXT NOT NULL,
                    step INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    budget INTEGER NOT NULL DEFAULT 20,
                    payload TEXT NOT NULL DEFAULT '{}',
                    result TEXT NOT NULL DEFAULT '{}',
                    created TEXT NOT NULL,
                    updated TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_state_created ON tasks(state, created);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_journal_task_id ON journal(task_id, id);"
            )

    def create_task(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        budget: int = DEFAULT_STEP_BUDGET,
        payload: dict[str, Any] | None = None,
        reason: str = "enqueued",
    ) -> dict[str, Any]:
        tid = task_id or f"task_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        started_mono = time.monotonic()
        enriched_payload = dict(payload or {})
        enriched_payload.setdefault("_wall_start_mono", started_mono)
        enriched_payload.setdefault("_wall_start_iso", now)

        with self._locked_conn() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, goal, state, step, attempts, budget, payload, result, created, updated)
                VALUES (?, ?, 'queued', 0, 0, ?, ?, '{}', ?, ?)
                """,
                (
                    tid,
                    goal,
                    max(1, int(budget)),
                    json.dumps(enriched_payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO journal (task_id, timestamp, from_state, to_state, reason)
                VALUES (?, ?, 'new', 'queued', ?)
                """,
                (tid, now, _one_line_reason(reason)),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
        return self._row_to_dict(row)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._locked_conn() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def next_resumable_or_queued(self) -> dict[str, Any] | None:
        with self._locked_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM tasks
                WHERE state IN ('planning', 'acting')
                ORDER BY updated ASC, created ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE state = 'queued'
                    ORDER BY created ASC
                    LIMIT 1
                    """
                ).fetchone()
        return self._row_to_dict(row) if row else None

    def transition(
        self,
        task_id: str,
        to_state: str,
        reason: str,
        *,
        step: int | None = None,
        attempts: int | None = None,
        payload_patch: dict[str, Any] | None = None,
        result_patch: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        if to_state not in VALID_STATES:
            raise ValueError(f"Invalid target state: {to_state}")

        line_reason = _one_line_reason(reason)
        now = _now_iso()

        with self._locked_conn() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task_id: {task_id}")

            from_state = str(row["state"])
            if not force and from_state != to_state:
                allowed = ALLOWED_TRANSITIONS.get(from_state, frozenset())
                if to_state not in allowed:
                    raise ValueError(f"Disallowed transition {from_state} -> {to_state} for {task_id}")

            new_step = int(row["step"]) if step is None else int(step)
            new_attempts = int(row["attempts"]) if attempts is None else int(attempts)

            payload_obj = json.loads(row["payload"] or "{}")
            if from_state == "queued" and to_state == "planning":
                payload_obj["_wall_start_mono"] = time.monotonic()
                payload_obj["_wall_start_iso"] = now
            if payload_patch:
                payload_obj.update(payload_patch)

            result_obj = json.loads(row["result"] or "{}")
            if result_patch:
                result_obj.update(result_patch)
            if to_state == "failed":
                result_obj["failure_reason"] = line_reason

            conn.execute(
                """
                UPDATE tasks
                SET state = ?, step = ?, attempts = ?, payload = ?, result = ?, updated = ?
                WHERE id = ?
                """,
                (
                    to_state,
                    new_step,
                    new_attempts,
                    json.dumps(payload_obj, ensure_ascii=False),
                    json.dumps(result_obj, ensure_ascii=False),
                    now,
                    task_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO journal (task_id, timestamp, from_state, to_state, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, now, from_state, to_state, line_reason),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        updated_dict = self._row_to_dict(updated)
        if to_state in TERMINAL_STATES:
            try:
                from jarvis import queue as task_queue
                task_queue.sync_bridged_status(
                    task_id,
                    to_state,
                    result=updated_dict.get("result"),
                    queue_path=self.db_path.parent / "queue.json",
                )
            except Exception:
                pass
        return updated_dict

    def log_journal(self, task_id: str, reason: str, *, state_override: str | None = None) -> None:
        line_reason = _one_line_reason(reason)
        now = _now_iso()
        with self._locked_conn() as conn:
            row = conn.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()
            cur_state = state_override or (str(row["state"]) if row else "unknown")
            conn.execute(
                """
                INSERT INTO journal (task_id, timestamp, from_state, to_state, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, now, cur_state, cur_state, line_reason),
            )

    def recent_journal(self, task_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._locked_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, task_id, timestamp, from_state, to_state, reason
                FROM journal
                WHERE task_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (task_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "goal": row["goal"],
            "state": row["state"],
            "step": int(row["step"]),
            "attempts": int(row["attempts"]),
            "budget": int(row["budget"]),
            "payload": json.loads(row["payload"] or "{}"),
            "result": json.loads(row["result"] or "{}"),
            "created": row["created"],
            "updated": row["updated"],
        }


def _elapsed_wall_seconds(task: dict[str, Any]) -> float:
    payload = task.get("payload") or {}
    start_mono = payload.get("_wall_start_mono")
    if isinstance(start_mono, (int, float)):
        return max(0.0, time.monotonic() - float(start_mono))
    created_str = str(task.get("created") or "")
    if created_str:
        try:
            created_dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
            return max(0.0, (datetime.now(timezone.utc) - created_dt).total_seconds())
        except ValueError:
            pass
    return 0.0


def run_task_from_db(
    sm: TaskStateMachine,
    task_id: str,
    step_fn: Callable[[dict[str, Any], int], dict[str, Any]],
    *,
    max_wall_clock_sec: float = DEFAULT_WALL_CLOCK_SEC,
) -> dict[str, Any]:
    task = sm.get_task(task_id)
    if task is None:
        raise KeyError(f"Task not found: {task_id}")

    if task["state"] == "queued":
        task = sm.transition(task_id, "planning", f"picked_up_from_queue step={task['step']}")

    while True:
        task = sm.get_task(task_id)
        assert task is not None
        if task["state"] in TERMINAL_STATES:
            return task

        step_budget = min(int(task.get("budget") or DEFAULT_STEP_BUDGET), DEFAULT_STEP_BUDGET)
        current_step = int(task.get("step") or 0)
        elapsed = _elapsed_wall_seconds(task)

        if current_step >= step_budget:
            return sm.transition(
                task_id,
                "failed",
                f"step_budget_exceeded step={current_step} budget={step_budget}",
            )

        if elapsed >= max_wall_clock_sec:
            return sm.transition(
                task_id,
                "failed",
                f"wall_clock_limit_exceeded elapsed={elapsed:.2f}s limit={max_wall_clock_sec:.2f}s",
            )

        if task["state"] == "planning":
            task = sm.transition(task_id, "acting", f"executing_step={current_step + 1}")

        next_step = current_step + 1
        outcome = step_fn(task, next_step) or {}

        if outcome.get("waiting_approval"):
            return sm.transition(
                task_id,
                "waiting_approval",
                str(outcome.get("reason") or f"approval_required step={next_step}"),
                step=next_step,
                payload_patch=outcome.get("payload_patch"),
                result_patch=outcome.get("result_patch"),
            )

        if outcome.get("failed"):
            return sm.transition(
                task_id,
                "failed",
                str(outcome.get("reason") or f"step_failed step={next_step}"),
                step=next_step,
                payload_patch=outcome.get("payload_patch"),
                result_patch=outcome.get("result_patch"),
            )

        if outcome.get("done"):
            return sm.transition(
                task_id,
                "done",
                str(outcome.get("reason") or f"completed_at_step={next_step}"),
                step=next_step,
                payload_patch=outcome.get("payload_patch"),
                result_patch=outcome.get("result_patch"),
            )

        sm.transition(
            task_id,
            "planning",
            _one_line_reason(outcome.get("reason") or f"step_{next_step}_complete"),
            step=next_step,
            payload_patch=outcome.get("payload_patch"),
            result_patch=outcome.get("result_patch"),
        )


def call_tool_with_retry(
    sm: TaskStateMachine,
    task_id: str,
    tool_name: str,
    fn: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_TOOL_MAX_ATTEMPTS,
    base_delay_sec: float = 0.25,
    max_delay_sec: float = 4.0,
) -> tuple[bool, T | None, str | None]:
    last_err = ""
    attempts_limit = max(1, int(max_attempts))
    for attempt in range(1, attempts_limit + 1):
        try:
            value = fn()
            sm.log_journal(
                task_id,
                f"tool={tool_name} attempt={attempt}/{attempts_limit} status=ok",
            )
            return True, value, None
        except Exception as exc:
            last_err = _one_line_reason(f"{type(exc).__name__}: {exc}")
            sm.log_journal(
                task_id,
                f"tool={tool_name} attempt={attempt}/{attempts_limit} status=error err={last_err}",
            )
            if attempt < attempts_limit:
                delay = min(max_delay_sec, base_delay_sec * (2 ** (attempt - 1)))
                time.sleep(delay)

    fail_reason = f"tool_retries_exhausted tool={tool_name} attempts={attempts_limit} last_err={last_err}"
    sm.transition(task_id, "failed", fail_reason)
    return False, None, fail_reason

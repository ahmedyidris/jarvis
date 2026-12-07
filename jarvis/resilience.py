"""Sleep/restart resilience: heartbeat gap detection, stuck-task recovery, and batch resume."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

from jarvis import queue as task_queue
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import is_pid_alive as _os_pid_alive, is_stopped, sanitize_record

DEFAULT_GAP_THRESHOLD_SECONDS = 120.0
DEFAULT_STUCK_SECONDS = 2700.0


def _utc_now(now_dt: datetime | None = None) -> datetime:
    if now_dt is None:
        return datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        return now_dt.replace(tzinfo=timezone.utc)
    return now_dt.astimezone(timezone.utc)


def _parse_iso(raw: str | None) -> datetime | None:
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


def is_pid_alive(pid: int | None) -> bool:
    """Return True if a Jarvis worker PID appears alive on this host."""
    if not _os_pid_alive(pid):
        return False
    if os.name != "nt":
        cmdline_file = Path(f"/proc/{int(pid)}/cmdline")
        if cmdline_file.is_file():
            try:
                cmd = cmdline_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                if cmd and ("jarvis" not in cmd and "python" not in cmd and "pytest" not in cmd):
                    return False
            except OSError:
                pass
    return True


def resolve_resilience_state_path(cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    return get_path(config, "data_dir") / "resilience_state.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitize_record(payload, preserve_home=True), indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_resilience_state(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    path = resolve_resilience_state_path(cfg)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_resilience_state(cfg: dict[str, Any] | None, state: dict[str, Any]) -> Path:
    path = resolve_resilience_state_path(cfg)
    _atomic_write_json(path, state)
    return path


def detect_time_gap(
    cfg: dict[str, Any] | None = None,
    *,
    now_dt: datetime | None = None,
    gap_threshold_s: float = DEFAULT_GAP_THRESHOLD_SECONDS,
    update_heartbeat: bool = True,
) -> dict[str, Any]:
    """Detect whether wall-clock time jumped (sleep/wake or container restart) since last heartbeat."""
    config = cfg or load_config()
    now = _utc_now(now_dt)
    now_epoch = now.timestamp()
    state = load_resilience_state(config)

    prev_epoch = state.get("last_heartbeat_epoch")
    prev_iso = state.get("last_heartbeat_iso")
    if prev_epoch is None:
        sched_path = get_path(config, "data_dir") / "scheduler_state.json"
        if sched_path.is_file():
            try:
                sched_raw = json.loads(sched_path.read_text(encoding="utf-8"))
                if isinstance(sched_raw, dict):
                    epochs = [
                        float(v["last_run_epoch"])
                        for v in sched_raw.values()
                        if isinstance(v, dict) and v.get("last_run_epoch") is not None
                    ]
                    if epochs:
                        prev_epoch = max(epochs)
                        prev_iso = datetime.fromtimestamp(prev_epoch, tz=timezone.utc).isoformat()
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

    gap_seconds = 0.0
    if prev_epoch is not None:
        try:
            gap_seconds = max(0.0, now_epoch - float(prev_epoch))
        except (TypeError, ValueError):
            gap_seconds = 0.0

    time_passed = bool(prev_epoch is not None and gap_seconds >= float(gap_threshold_s))

    if update_heartbeat:
        next_state = dict(state)
        next_state["last_heartbeat_epoch"] = round(now_epoch, 3)
        next_state["last_heartbeat_iso"] = now.isoformat(timespec="seconds")
        if time_passed and prev_epoch is not None:
            next_state["last_wake_gap_seconds"] = round(gap_seconds, 2)
            next_state["last_wake_detected_at"] = now.isoformat(timespec="seconds")
        save_resilience_state(config, next_state)

    return {
        "previous_heartbeat_iso": prev_iso,
        "current_iso": now.isoformat(timespec="seconds"),
        "gap_seconds": round(gap_seconds, 2),
        "time_passed": bool(time_passed),
    }


def record_last_run(
    cfg: dict[str, Any] | None,
    *,
    source: str,
    now_dt: datetime | None = None,
) -> None:
    """Persist the latest execution timestamp in resilience_state.json."""
    config = cfg or load_config()
    now = _utc_now(now_dt)
    state = load_resilience_state(config)
    state["last_run_iso"] = now.isoformat(timespec="seconds")
    state["last_run_epoch"] = round(now.timestamp(), 3)
    state["last_run_source"] = str(source)
    state["last_heartbeat_epoch"] = round(now.timestamp(), 3)
    state["last_heartbeat_iso"] = now.isoformat(timespec="seconds")
    save_resilience_state(config, state)


def recover_unfinished_work(
    cfg: dict[str, Any] | None = None,
    *,
    now_dt: datetime | None = None,
    stale_seconds: float = DEFAULT_STUCK_SECONDS,
    gap_threshold_s: float = DEFAULT_GAP_THRESHOLD_SECONDS,
    pid_checker: Callable[[int | None], bool] | None = None,
    run_queued: bool = False,
    runner_fn: Callable[[dict[str, Any]], Any] | None = None,
    batch_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    update_heartbeat: bool = True,
) -> dict[str, Any]:
    """Idempotently detect sleep/restart gaps, requeue stuck tasks, and resume unfinished clip batches."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    if is_stopped(config):
        return {"halted": True, "changed": False, "requeued_tasks": [], "failed_tasks": [], "batch_resumed": False}

    now = _utc_now(now_dt)
    gap_info = detect_time_gap(
        config,
        now_dt=now,
        gap_threshold_s=gap_threshold_s,
        update_heartbeat=update_heartbeat,
    )

    checker = pid_checker or is_pid_alive
    q_recovery = task_queue.recover_stuck_tasks(
        cfg=config,
        stale_seconds=stale_seconds,
        pid_checker=checker,
        now_dt=now,
    )

    if batch_fn is not None:
        batch_recovery = batch_fn(config)
    else:
        from jarvis.clip_batch import resume_clip_batch

        batch_recovery = resume_clip_batch(cfg=config, pid_checker=checker)

    batch_resumed = bool(isinstance(batch_recovery, dict) and batch_recovery.get("resumed"))
    tasks_executed = 0
    if run_queued:
        queued_items = task_queue.list(status="queued", cfg=config)
        if queued_items:
            if runner_fn is not None:
                for _ in queued_items:
                    if is_stopped(config):
                        break
                    out = runner_fn(config)
                    if out is None:
                        break
                    tasks_executed += 1
            else:
                from jarvis.runner import run_once

                for _ in queued_items:
                    if is_stopped(config):
                        break
                    out = run_once(config)
                    if out is None:
                        break
                    tasks_executed += 1

    changed = bool(
        q_recovery.get("changed")
        or batch_resumed
        or tasks_executed > 0
    )

    if changed:
        state = load_resilience_state(config)
        state["last_recovery_iso"] = now.isoformat(timespec="seconds")
        state["last_recovery"] = {
            "requeued_tasks": list(q_recovery.get("requeued") or []),
            "failed_tasks": list(q_recovery.get("failed") or []),
            "batch_resumed": batch_resumed,
            "tasks_executed": tasks_executed,
        }
        save_resilience_state(config, state)

    return {
        "halted": False,
        "changed": changed,
        "gap": gap_info,
        "requeued_tasks": list(q_recovery.get("requeued") or []),
        "failed_tasks": list(q_recovery.get("failed") or []),
        "batch_resumed": batch_resumed,
        "batch_result": batch_recovery,
        "tasks_executed": tasks_executed,
    }


def check_wake_and_recover(
    cfg: dict[str, Any] | None = None,
    *,
    now_dt: datetime | None = None,
    gap_threshold_s: float = DEFAULT_GAP_THRESHOLD_SECONDS,
    stale_seconds: float = DEFAULT_STUCK_SECONDS,
    pid_checker: Callable[[int | None], bool] | None = None,
) -> dict[str, Any]:
    """Lightweight tick helper: only runs recovery if a wall-clock sleep gap was detected."""
    config = cfg or load_config()
    if is_stopped(config):
        return {"halted": True, "changed": False, "woke": False}

    gap_info = detect_time_gap(
        config,
        now_dt=now_dt,
        gap_threshold_s=gap_threshold_s,
        update_heartbeat=True,
    )
    if not gap_info["time_passed"]:
        return {"halted": False, "changed": False, "woke": False, "gap": gap_info}

    res = recover_unfinished_work(
        config,
        now_dt=now_dt,
        stale_seconds=stale_seconds,
        gap_threshold_s=gap_threshold_s,
        pid_checker=pid_checker,
        update_heartbeat=False,
    )
    res["woke"] = True
    return res


def get_resilience_snapshot(
    cfg: dict[str, Any] | None = None,
    *,
    now_dt: datetime | None = None,
    stale_seconds: float = DEFAULT_STUCK_SECONDS,
    pid_checker: Callable[[int | None], bool] | None = None,
) -> dict[str, Any]:
    """Read-only summary of queue counts, last run time, clip batch state, and stuck jobs."""
    config = cfg or load_config()
    now = _utc_now(now_dt)
    checker = pid_checker or is_pid_alive
    tasks = task_queue.list(cfg=config)

    counts = {
        "queued": 0,
        "running": 0,
        "completed": 0,
        "failed": 0,
        "waiting_approval": 0,
    }
    queued_preview: list[dict[str, str]] = []
    for t in tasks:
        st = str(t.get("status") or "unknown")
        if st in counts:
            counts[st] += 1
        if st == "queued" and len(queued_preview) < 3:
            queued_preview.append({"id": str(t.get("id", "")), "goal": str(t.get("text") or t.get("goal") or "")[:60]})

    stuck_jobs = task_queue.find_stuck_tasks(
        tasks=tasks,
        cfg=config,
        stale_seconds=stale_seconds,
        pid_checker=checker,
        now_dt=now,
    )

    data_dir = get_path(config, "data_dir")
    batch_state_path = data_dir / "clip_batch_state.json"
    manifest_latest_path = data_dir / "clip_batch_manifest_latest.json"
    batch_info: dict[str, Any] = {"status": "none", "outputs": 0, "clips_seen": 0, "stuck": False}
    if batch_state_path.is_file():
        try:
            bs = json.loads(batch_state_path.read_text(encoding="utf-8"))
            if isinstance(bs, dict):
                b_pid = bs.get("worker_pid")
                b_status = str(bs.get("status") or "unknown")
                b_stuck = b_status == "running" and not checker(b_pid)
                entries = bs.get("entries") if isinstance(bs.get("entries"), list) else []
                done_clips = sum(len(e.get("completed_windows") or {}) for e in entries if isinstance(e, dict))
                batch_info = {
                    "batch_id": bs.get("batch_id"),
                    "status": b_status,
                    "clips_seen": len(entries),
                    "outputs": done_clips,
                    "updated_at": bs.get("updated_at"),
                    "stuck": b_stuck,
                }
                if b_stuck:
                    stuck_jobs.append(
                        {
                            "id": str(bs.get("batch_id") or "clip_batch"),
                            "kind": "clip_batch",
                            "reason": f"batch running with dead worker pid={b_pid}",
                        }
                    )
        except (OSError, json.JSONDecodeError):
            pass
    elif manifest_latest_path.is_file():
        try:
            ml = json.loads(manifest_latest_path.read_text(encoding="utf-8"))
            if isinstance(ml, dict):
                batch_info = {
                    "batch_id": ml.get("batch_id"),
                    "status": str(ml.get("status") or "unknown"),
                    "clips_seen": int(ml.get("clips_seen") or 0),
                    "outputs": int(ml.get("outputs_produced") or 0),
                    "updated_at": ml.get("updated_at") or ml.get("finished_at"),
                    "stuck": str(ml.get("status")) == "running",
                }
        except (OSError, json.JSONDecodeError):
            pass

    # Compute latest run timestamp across resilience_state, scheduler_state, queue, and clip batch.
    candidates: list[tuple[datetime, str]] = []
    res_state = load_resilience_state(config)
    for key, src_label in (("last_run_iso", res_state.get("last_run_source") or "resilience"), ("last_heartbeat_iso", "heartbeat")):
        dt = _parse_iso(res_state.get(key))
        if dt is not None:
            candidates.append((dt, str(src_label)))

    sched_path = data_dir / "scheduler_state.json"
    if sched_path.is_file():
        try:
            sched = json.loads(sched_path.read_text(encoding="utf-8"))
            if isinstance(sched, dict):
                for jname, jstate in sched.items():
                    if not isinstance(jstate, dict):
                        continue
                    dt = _parse_iso(jstate.get("last_run_iso"))
                    if dt is None and jstate.get("last_run_epoch") is not None:
                        dt = datetime.fromtimestamp(float(jstate["last_run_epoch"]), tz=timezone.utc)
                    if dt is not None:
                        candidates.append((dt, f"scheduler:{jname}"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    for t in tasks:
        for tkey in ("finished_at", "started_at", "updated_at"):
            dt = _parse_iso(t.get(tkey))
            if dt is not None:
                candidates.append((dt, f"task:{t.get('id')}"))

    b_dt = _parse_iso(batch_info.get("updated_at"))
    if b_dt is not None:
        candidates.append((b_dt, f"clip_batch:{batch_info.get('batch_id')}"))

    last_run_iso = "never"
    last_run_source = "none"
    if candidates:
        best_dt, best_src = max(candidates, key=lambda x: x[0])
        last_run_iso = best_dt.isoformat(timespec="seconds")
        last_run_source = best_src

    return {
        "stopped": is_stopped(config),
        "queue_counts": counts,
        "queued_preview": queued_preview,
        "last_run_iso": last_run_iso,
        "last_run_source": last_run_source,
        "clip_batch": batch_info,
        "stuck_jobs": stuck_jobs,
    }

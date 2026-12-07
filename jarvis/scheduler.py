"""Lightweight always-on job scheduler for Jarvis."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import logging
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.safety import LowMemoryError, apply_process_memory_cap, is_stopped, require_ram_headroom

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def load_scheduler_state(state_path: Path) -> dict[str, dict[str, Any]]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_scheduler_state(state_path: Path, state: dict[str, dict[str, Any]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, state_path)


def resolve_command(raw_command: str | list[str]) -> list[str]:
    """Expand command templates, replacing {python} with current interpreter."""
    if isinstance(raw_command, str):
        parts = shlex.split(raw_command)
    else:
        parts = [str(part) for part in raw_command]
    return [sys.executable if part == "{python}" else part for part in parts]


def is_job_due(
    job: dict[str, Any],
    job_state: dict[str, Any] | None,
    now_dt: datetime | None = None,
) -> bool:
    """Return True if an enabled job is due based on time_of_day or interval."""
    if not job.get("enabled", True):
        return False

    now = now_dt or datetime.now()
    state = job_state or {}

    time_of_day = job.get("time_of_day")
    if time_of_day:
        try:
            hh_str, mm_str = str(time_of_day).strip().split(":", 1)
            target_hour, target_min = int(hh_str), int(mm_str)
        except ValueError:
            return False
        today_str = now.strftime("%Y-%m-%d")
        last_date = str(state.get("last_run_local_date") or "").strip()
        if last_date == today_str:
            return False
        yesterday_str = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        if last_date and last_date < yesterday_str:
            return True
        return (now.hour, now.minute) >= (target_hour, target_min)

    interval_minutes = job.get("interval_minutes")
    interval_seconds = job.get("interval_seconds", job.get("interval"))
    if interval_minutes is not None:
        interval_sec = float(interval_minutes) * 60.0
    elif interval_seconds is not None:
        interval_sec = float(interval_seconds)
    else:
        return False

    last_epoch = state.get("last_run_epoch")
    if last_epoch is None:
        return True
    return (now.timestamp() - float(last_epoch)) >= max(1.0, interval_sec)


def execute_job(
    job: dict[str, Any],
    cfg: dict[str, Any],
    logger: logging.Logger,
    state: dict[str, dict[str, Any]],
    state_path: Path,
    *,
    ram_override: dict[str, int] | None = None,
) -> int:
    """Run one job command and record outcome in scheduler state."""
    if is_stopped(cfg):
        logger.warning("Kill switch active (STOP file present); refusing scheduled job '%s'.", job.get("name"))
        return 2
    name = str(job["name"])
    if job.get("heavy"):
        try:
            require_ram_headroom(cfg, job_name=name, meminfo_override=ram_override)
        except LowMemoryError as exc:
            logger.warning("%s", exc)
            return 3
    apply_process_memory_cap(cfg=cfg)
    cmd = resolve_command(job["command"])
    timeout = float(job.get("timeout_seconds", 600))
    cwd = get_path(cfg, "jarvis_home")

    logger.info("Running job '%s': %s", name, " ".join(cmd))
    started = time.monotonic()
    now_dt = datetime.now()
    returncode = -1
    summary = ""

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        returncode = proc.returncode
        combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        summary = combined.splitlines()[-1][:240] if combined else ""
        if returncode == 0:
            logger.info("Job '%s' finished (rc=0, %.2fs)%s", name, time.monotonic() - started, f": {summary}" if summary else "")
        else:
            logger.error("Job '%s' failed (rc=%d, %.2fs): %s", name, returncode, time.monotonic() - started, summary)
    except Exception as exc:
        summary = f"{type(exc).__name__}: {exc}"
        logger.exception("Job '%s' raised an exception: %s", name, exc)

    duration = round(time.monotonic() - started, 2)
    state[name] = {
        "last_run_epoch": now_dt.timestamp(),
        "last_run_local_date": now_dt.strftime("%Y-%m-%d"),
        "last_run_iso": now_dt.isoformat(timespec="seconds"),
        "last_returncode": returncode,
        "last_duration_seconds": duration,
        "last_summary": summary,
    }
    save_scheduler_state(state_path, state)
    try:
        from jarvis.resilience import record_last_run

        record_last_run(cfg, source=f"scheduler:{name}", now_dt=now_dt)
    except Exception:
        pass
    return returncode


def run_due_jobs(cfg: dict[str, Any], logger: logging.Logger) -> int:
    """Evaluate all configured jobs and execute any that are due."""
    ensure_runtime_dirs(cfg)
    state_path = get_path(cfg, "data_dir") / "scheduler_state.json"
    state = load_scheduler_state(state_path)
    jobs = cfg.get("scheduler", {}).get("jobs", [])

    ran = 0
    for job in jobs:
        if _STOP_REQUESTED or is_stopped(cfg):
            break
        name = job.get("name")
        if not name or not job.get("command"):
            continue
        if is_job_due(job, state.get(name)):
            execute_job(job, cfg, logger, state, state_path)
            ran += 1
    return ran


def run_named_job(job_name: str, cfg: dict[str, Any], logger: logging.Logger) -> int:
    """Run a specific configured job by name immediately."""
    ensure_runtime_dirs(cfg)
    state_path = get_path(cfg, "data_dir") / "scheduler_state.json"
    state = load_scheduler_state(state_path)
    jobs = cfg.get("scheduler", {}).get("jobs", [])
    for job in jobs:
        if job.get("name") == job_name:
            return execute_job(job, cfg, logger, state, state_path)
    logger.error("Unknown scheduler job '%s'", job_name)
    return 1


def run_scheduler(cfg: dict[str, Any] | None = None, *, once: bool = False) -> int:
    """Run scheduler loop forever or once."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    logger = setup_logger("jarvis.scheduler", get_path(config, "logs_dir") / "scheduler.log")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if once:
        ran = run_due_jobs(config, logger)
        logger.info("Scheduler single pass completed (ran %d job(s)).", ran)
        return 0

    interval = float(config.get("scheduler", {}).get("check_interval_seconds", 15))
    logger.info("Starting scheduler daemon (check interval=%.1fs)", interval)
    try:
        from jarvis.resilience import check_wake_and_recover, recover_unfinished_work

        recover_unfinished_work(config, run_queued=False)
    except Exception:
        check_wake_and_recover = None  # type: ignore[assignment]

    while not _STOP_REQUESTED:
        if is_stopped(config):
            logger.warning("Kill switch STOP detected; stopping scheduler daemon.")
            break
        if check_wake_and_recover is not None:
            try:
                check_wake_and_recover(config, gap_threshold_s=max(60.0, interval * 4))
            except Exception:
                pass
        try:
            run_due_jobs(config, logger)
        except Exception as exc:
            logger.exception("Unexpected error in scheduler loop (recovering): %s", exc)
        slept = 0.0
        while slept < interval and not _STOP_REQUESTED:
            step = min(0.5, interval - slept)
            time.sleep(step)
            slept += step

    logger.info("Scheduler daemon stopped cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis job scheduler")
    parser.add_argument("--once", action="store_true", help="Check and run any due jobs once, then exit.")
    parser.add_argument("--run-job", type=str, help="Run a named job immediately.")
    parser.add_argument("--list", action="store_true", help="List configured jobs and current state.")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.list:
        state_path = get_path(cfg, "data_dir") / "scheduler_state.json"
        state = load_scheduler_state(state_path)
        for job in cfg.get("scheduler", {}).get("jobs", []):
            name = job.get("name")
            print(json.dumps({"job": job, "state": state.get(name)}, indent=2))
        return 0

    if args.run_job:
        logger = setup_logger("jarvis.scheduler", get_path(cfg, "logs_dir") / "scheduler.log")
        return run_named_job(args.run_job, cfg, logger)

    return run_scheduler(cfg, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

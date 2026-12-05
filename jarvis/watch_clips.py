"""Clip inbox watcher daemon for Jarvis.

Watches ~/jarvis-clips/inbox for new MP4 files, waits until each file stops
changing, skips non-MP4 and already-processed files, never dies on one bad file,
and supports both daemon mode and --once mode.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import signal
import time
from typing import Any

from jarvis.clipper import process_clip
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.safety import apply_process_memory_cap, check_ram_headroom, is_stopped

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def load_processed_state(state_path: Path) -> dict[str, dict[str, Any]]:
    """Load processed clip ledger from disk, tolerating missing or corrupt JSON."""
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_processed_state(state_path: Path, state: dict[str, dict[str, Any]]) -> None:
    """Atomically write processed clip ledger."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, state_path)


def is_eligible_file(path: Path, allowed_extensions: set[str]) -> bool:
    """Return True if path is a visible regular file with an allowed MP4 extension."""
    if not path.is_file():
        return False
    name = path.name
    if name.startswith(".") or name.endswith(".tmp") or name.endswith(".part"):
        return False
    return path.suffix.lower() in allowed_extensions


def file_signature(path: Path) -> tuple[int, int]:
    """Return (size_bytes, mtime_ns) for change detection."""
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns)


def wait_for_file_stability(
    path: Path,
    *,
    checks: int,
    wait_seconds: float,
    max_polls: int = 10,
    logger: logging.Logger | None = None,
) -> tuple[int, int] | None:
    """Wait until file size and mtime remain constant across consecutive checks."""
    try:
        prev = file_signature(path)
    except OSError:
        return None

    stable_count = 0
    for _ in range(max_polls):
        if _STOP_REQUESTED:
            return None
        time.sleep(max(0.1, wait_seconds))
        if not path.is_file():
            return None
        try:
            curr = file_signature(path)
        except OSError:
            return None

        if curr == prev and curr[0] > 0:
            stable_count += 1
            if stable_count >= max(1, checks - 1):
                return curr
        else:
            stable_count = 0
            prev = curr
            if logger:
                logger.info("Waiting for %s to finish writing (size=%d)", path.name, curr[0])
    return None


def scan_inbox_once(
    cfg: dict[str, Any],
    logger: logging.Logger,
    *,
    state_path: Path | None = None,
    ram_override: dict[str, int] | None = None,
) -> dict[str, int]:
    """Process all newly arrived stable MP4 files in inbox once."""
    ensure_runtime_dirs(cfg, include_clips=True)
    if is_stopped(cfg):
        logger.warning("Kill switch active (STOP file present); skipping inbox scan.")
        return {"processed": 0, "skipped": 0, "failed": 0, "ignored": 0, "halted": 1}
    ram_check = check_ram_headroom(cfg, heavy_job=True, meminfo_override=ram_override)
    if not ram_check["ok"]:
        logger.warning(
            "Low RAM (%d MB available < %d MB threshold); skipping heavy clip processing.",
            ram_check["available_mb"],
            ram_check["threshold_mb"],
        )
        return {"processed": 0, "skipped": 0, "failed": 0, "ignored": 0, "low_ram": 1}
    apply_process_memory_cap(cfg=cfg)
    inbox_dir = get_path(cfg, "clips_inbox")
    data_dir = get_path(cfg, "data_dir")
    ledger_path = state_path or (data_dir / "processed_clips.json")

    watcher_cfg = cfg.get("watcher", {})
    allowed_exts = {ext.lower() for ext in watcher_cfg.get("allowed_extensions", [".mp4"])}
    stability_wait = float(watcher_cfg.get("stability_wait_seconds", 2.0))
    stability_checks = int(watcher_cfg.get("stability_checks", 2))

    state = load_processed_state(ledger_path)
    stats = {"processed": 0, "skipped": 0, "failed": 0, "ignored": 0}

    try:
        entries = sorted(inbox_dir.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        logger.error("Could not list inbox directory %s: %s", inbox_dir, exc)
        return stats

    for entry in entries:
        if _STOP_REQUESTED:
            break
        if not is_eligible_file(entry, allowed_exts):
            if entry.is_file():
                stats["ignored"] += 1
                logger.debug("Ignored non-MP4 or temp file: %s", entry.name)
            continue

        try:
            current_sig = file_signature(entry)
        except OSError as exc:
            logger.warning("Could not stat %s: %s", entry.name, exc)
            continue

        prev_record = state.get(entry.name)
        if prev_record and (
            prev_record.get("size") == current_sig[0]
            and prev_record.get("mtime_ns") == current_sig[1]
            and prev_record.get("status") in {"done", "failed", "skipped", "low_confidence"}
        ):
            stats["skipped"] += 1
            continue

        logger.info("Detected candidate MP4 in inbox: %s (size=%d)", entry.name, current_sig[0])
        stable_sig = wait_for_file_stability(
            entry,
            checks=stability_checks,
            wait_seconds=stability_wait,
            logger=logger,
        )
        if stable_sig is None:
            logger.info("File %s is not stable yet or disappeared; will retry next scan.", entry.name)
            continue

        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            result = process_clip(entry, cfg=cfg, logger=logger)
            if result.get("skipped") or result.get("status") in {"skipped", "low_confidence"}:
                clip_status = "low_confidence" if result.get("status") == "low_confidence" else "skipped"
                state[entry.name] = {
                    "status": clip_status,
                    "size": stable_sig[0],
                    "mtime_ns": stable_sig[1],
                    "processed_at": now_iso,
                    "local_date": datetime.now().strftime("%Y-%m-%d"),
                    **result,
                    "status": clip_status,
                }
                save_processed_state(ledger_path, state)
                stats["skipped"] += 1
                logger.warning(
                    "Skipped %s (%s); continuing batch.",
                    entry.name,
                    result.get("reason") or "low language confidence",
                )
                continue

            state[entry.name] = {
                **result,
                "status": "done",
                "size": stable_sig[0],
                "mtime_ns": stable_sig[1],
                "processed_at": now_iso,
                "local_date": datetime.now().strftime("%Y-%m-%d"),
            }
            save_processed_state(ledger_path, state)
            stats["processed"] += 1
            logger.info(
                "Successfully processed %s -> %s [%.2fs..%.2fs] (%s)",
                entry.name,
                Path(result["output"]).name,
                result["start"],
                result["end"],
                result["selection_source"],
            )
        except Exception as exc:
            logger.exception("Failed processing %s (continuing watcher): %s", entry.name, exc)
            state[entry.name] = {
                "status": "failed",
                "size": stable_sig[0],
                "mtime_ns": stable_sig[1],
                "processed_at": now_iso,
                "local_date": datetime.now().strftime("%Y-%m-%d"),
                "input": str(entry),
                "error": str(exc),
            }
            save_processed_state(ledger_path, state)
            stats["failed"] += 1

    return stats


def run_watcher(cfg: dict[str, Any] | None = None, once: bool = False) -> int:
    """Run clip watcher once or forever until terminated."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    logger = setup_logger("jarvis.watcher", get_path(config, "logs_dir") / "watcher.log")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    inbox_dir = get_path(config, "clips_inbox")
    poll_interval = float(config.get("watcher", {}).get("poll_interval_seconds", 3))

    if once:
        logger.info("Starting single-pass inbox scan on %s", inbox_dir)
        stats = scan_inbox_once(config, logger)
        logger.info("Single-pass scan finished: %s", json.dumps(stats))
        return 0

    logger.info("Starting clip watcher daemon on %s (poll=%.1fs)", inbox_dir, poll_interval)
    while not _STOP_REQUESTED:
        if is_stopped(config):
            logger.warning("Kill switch STOP detected; stopping clip watcher daemon.")
            break
        try:
            scan_inbox_once(config, logger)
        except Exception as exc:
            logger.exception("Unexpected error in watcher loop (recovering): %s", exc)
        slept = 0.0
        while slept < poll_interval and not _STOP_REQUESTED:
            step = min(0.5, poll_interval - slept)
            time.sleep(step)
            slept += step

    logger.info("Clip watcher daemon stopped cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch ~/jarvis-clips/inbox for new MP4 clips.")
    parser.add_argument("--once", action="store_true", help="Scan inbox once, process new clips, and exit.")
    args = parser.parse_args(argv)
    return run_watcher(once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

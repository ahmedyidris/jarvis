"""Daily activity digest generator writing logs/digest-YYYYMMDD.txt."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from jarvis.brain import get_brain_status
from jarvis.config import ensure_runtime_dirs, get_path, load_config


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _list_json_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".json")


def _paper_trading_paragraph(cfg: dict[str, Any]) -> str:
    try:
        from jarvis.paper_trader import get_digest_summary

        return get_digest_summary(cfg)
    except ImportError:
        return "Paper trading module is not enabled yet."
    except Exception as exc:
        return f"Paper trading summary unavailable ({type(exc).__name__}: {exc})."


def generate_daily_digest(
    cfg: dict[str, Any] | None = None,
    *,
    target_date: datetime | None = None,
) -> Path:
    """Build and write logs/digest-YYYYMMDD.txt summarizing today's Jarvis activity."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)

    now = target_date or datetime.now()
    date_compact = now.strftime("%Y%m%d")
    date_iso = now.strftime("%Y-%m-%d")
    logs_dir = get_path(config, "logs_dir")
    data_dir = get_path(config, "data_dir")
    digest_path = logs_dir / f"digest-{date_compact}.txt"

    brain_info = get_brain_status(config)
    clips_state = _read_json_dict(data_dir / "processed_clips.json")
    sched_state = _read_json_dict(data_dir / "scheduler_state.json")

    todays_clips = [
        (name, info)
        for name, info in sorted(clips_state.items())
        if isinstance(info, dict) and info.get("local_date") == date_iso
    ]

    todays_jobs = [
        (name, info)
        for name, info in sorted(sched_state.items())
        if isinstance(info, dict) and info.get("last_run_local_date") == date_iso
    ]

    pending_files = _list_json_files(get_path(config, "approvals_pending_dir"))
    approved_files = _list_json_files(get_path(config, "approvals_approved_dir"))

    lines: list[str] = [
        f"JARVIS DAILY DIGEST - {date_iso}",
        f"Generated: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Cloud Brain: {brain_info['mode']} (primary={brain_info['primary_model']}, fallback={brain_info['fallback_model']})",
        "",
        "1. CLIPS PROCESSED TODAY",
    ]
    if todays_clips:
        for name, info in todays_clips:
            status = info.get("status", "unknown")
            if status == "done":
                out_name = Path(str(info.get("output", ""))).name
                lines.append(
                    f"- {name} -> {out_name} [{info.get('start')}s..{info.get('end')}s] "
                    f"({info.get('selection_source', 'unknown')})"
                )
            else:
                lines.append(f"- {name} -> FAILED ({info.get('error', 'unknown error')})")
    else:
        lines.append(f"- None today (total tracked clips all-time: {len(clips_state)}).")

    lines.extend(["", "2. SCHEDULED JOBS RUN TODAY"])
    if todays_jobs:
        for name, info in todays_jobs:
            lines.append(
                f"- {name}: rc={info.get('last_returncode')} at {info.get('last_run_iso')} "
                f"({info.get('last_duration_seconds')}s)"
            )
    else:
        lines.append("- None recorded today.")

    lines.extend(
        [
            "",
            "3. APPROVAL QUEUE",
            f"- Pending approvals waiting for you: {len(pending_files)}",
            f"- Approved items in folder: {len(approved_files)}",
        ]
    )
    for pf in pending_files[:10]:
        req = _read_json_dict(pf)
        lines.append(f"  * {pf.name}: [{req.get('action_type', 'unknown')}] {req.get('description', '')}")

    lines.extend(["", "4. PAPER TRADING SUMMARY (PRETEND MONEY ONLY)", _paper_trading_paragraph(config)])

    try:
        from jarvis.autonomy import get_digest_autonomy_lines

        lines.extend(["", "5. DAILY INCOME AUTONOMY TOP 3", *get_digest_autonomy_lines(config), ""])
    except ImportError:
        lines.append("")

    digest_path.write_text("\n".join(lines), encoding="utf-8")
    return digest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Jarvis daily digest log.")
    parser.parse_args(argv)
    out = generate_daily_digest()
    print(f"Wrote daily digest to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

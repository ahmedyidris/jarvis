"""Morning summary report for Jarvis autonomous queue, runner, and approvals."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from jarvis import queue as task_queue
from jarvis.approvals import list_requests
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.money import format_daily_line, format_proof_ladder, get_daily_summary, get_proof_ladder
from jarvis.safety import redact_text, sanitize_record


def _read_recent_runner_entries(cfg: dict[str, Any], limit: int = 20) -> list[dict[str, Any]]:
    runner_dir = get_path(cfg, "logs_dir") / "runner"
    if not runner_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for log_file in sorted(runner_dir.glob("*.log"), key=lambda p: p.name)[-2:]:
        try:
            for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
                raw = line.strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        entries.append(parsed)
                except json.JSONDecodeError:
                    continue
        except OSError:
            continue
    return entries[-limit:]


def _extract_reason(result: Any) -> str:
    if isinstance(result, dict):
        return redact_text(str(result.get("reason") or result.get("error") or result))
    return redact_text(str(result or ""))


def generate_report(cfg: dict[str, Any] | None = None, *, log_limit: int = 20) -> dict[str, Any]:
    """Summarize ran, completed, failed, approval-pending, and queued Jarvis tasks."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    all_tasks = task_queue.list(cfg=config)

    queued = [t for t in all_tasks if t.get("status") == "queued"]
    running = [t for t in all_tasks if t.get("status") == "running"]
    completed = [t for t in all_tasks if t.get("status") == "completed"]
    failed = [t for t in all_tasks if t.get("status") == "failed"]
    waiting_tasks = [t for t in all_tasks if t.get("status") == "waiting_approval"]
    ran = [t for t in all_tasks if int(t.get("attempts", 0)) > 0 or t.get("status") != "queued"]

    pending_approvals = [
        {
            "file": path.name,
            "action_type": data.get("action_type"),
            "source": data.get("source"),
            "description": redact_text(str(data.get("description") or "")),
            "created_at": data.get("created_at"),
        }
        for path, data in list_requests(get_path(config, "approvals_pending_dir"))
    ]

    recent_logs = _read_recent_runner_entries(config, limit=log_limit)
    money_summary = get_daily_summary(config)
    return sanitize_record(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "ran": len(ran),
                "running": len(running),
                "completed": len(completed),
                "failed": len(failed),
                "waiting_approval": len(pending_approvals),
                "waiting_approval_tasks": len(waiting_tasks),
                "queued": len(queued),
            },
            "ran": [
                {
                    "id": t["id"],
                    "goal": t.get("text") or t.get("goal") or "",
                    "status": t["status"],
                    "attempts": t.get("attempts", 0),
                }
                for t in ran
            ],
            "completed": [
                {
                    "id": t["id"],
                    "goal": t.get("text") or t.get("goal") or "",
                    "skipped_paths": (
                        list((t.get("result") or {}).get("skipped_paths") or [])
                        if isinstance(t.get("result"), dict)
                        else []
                    ),
                }
                for t in completed
            ],
            "failed": [
                {
                    "id": t["id"],
                    "goal": t.get("text") or t.get("goal") or "",
                    "reason": _extract_reason(t.get("result")),
                    "result": t.get("result"),
                }
                for t in failed
            ],
            "waiting_approvals": pending_approvals,
            "waiting_approval_tasks": [
                {"id": t["id"], "goal": t.get("text") or t.get("goal") or "", "result": t.get("result")}
                for t in waiting_tasks
            ],
            "queued": [
                {
                    "id": t["id"],
                    "goal": t.get("text") or t.get("goal") or "",
                    "created": t.get("created_at") or t.get("created"),
                }
                for t in queued
            ],
            "money_summary": money_summary,
            "money_line": format_daily_line(money_summary),
            "proof_ladder": get_proof_ladder(config),
            "recent_runner_steps": recent_logs,
        }
    )


def format_report(report: dict[str, Any]) -> str:
    """Render structured morning report into crisp terminal text."""
    counts = report.get("counts", {})
    money_line = str(report.get("money_line") or format_daily_line(report.get("money_summary") or {}))
    ladder_block = format_proof_ladder(report.get("proof_ladder") or {})
    lines = [
        ladder_block,
        "",
        f"=== JARVIS MORNING REPORT ({report.get('generated_at', '')}) ===",
        f"Queued tasks: {counts.get('queued', 0)} | Ran: {counts.get('ran', 0)} | Completed: {counts.get('completed', 0)} | Failed: {counts.get('failed', 0)} | Waiting approval: {counts.get('waiting_approval', 0)}",
        money_line,
        "",
        "Ran:",
    ]
    ran = report.get("ran", [])
    if ran:
        for t in ran[-10:]:
            lines.append(f"  - [{t.get('status')}] {t.get('id')}: {t.get('goal')} (attempts={t.get('attempts')})")
    else:
        lines.append("  (none)")

    lines.append("Completed:")
    completed = report.get("completed", [])
    if completed:
        for t in completed[-10:]:
            skipped = t.get("skipped_paths") or []
            suffix = f" (skipped: {', '.join(skipped)})" if skipped else ""
            lines.append(f"  - {t.get('id')}: {t.get('goal')}{suffix}")
    else:
        lines.append("  (none)")

    lines.append("Failed:")
    failed = report.get("failed", [])
    if failed:
        for t in failed[-10:]:
            reason = t.get("reason") or _extract_reason(t.get("result"))
            suffix = f" — reason: {reason}" if reason else ""
            lines.append(f"  - {t.get('id')}: {t.get('goal')}{suffix}")
    else:
        lines.append("  (none)")

    lines.append("Waiting on Your Approval:")
    waiting = report.get("waiting_approvals", [])
    if waiting:
        for item in waiting:
            lines.append(f"  - [{item.get('action_type')}] {item.get('file')}: {item.get('description')}")
    else:
        lines.append("  (none)")

    lines.append(f"Queued ({counts.get('queued', 0)}):")
    queued = report.get("queued", [])
    if queued:
        for t in queued[:10]:
            lines.append(f"  - {t.get('id')}: {t.get('goal')}")
    else:
        lines.append("  (none)")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print Jarvis morning autonomous report")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON report")
    args = parser.parse_args(argv)

    cfg = load_config()
    report = generate_report(cfg)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compact operational status command for Jarvis (`python -m jarvis.status`)."""
from __future__ import annotations

import argparse
import json
from typing import Any

from .config import load_config
from .resilience import get_resilience_snapshot, recover_unfinished_work


def _clip_text(value: Any, limit: int = 44) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)] + "..."


def format_status(
    snapshot: dict[str, Any],
    recovery: dict[str, Any] | None = None,
) -> str:
    """Format queue, last run time, clip batch, and stuck jobs in under 10 lines."""
    stopped = bool(snapshot.get("stopped"))
    state_label = "STOPPED (kill switch)" if stopped else "OK"
    if recovery is not None:
        requeued = len(recovery.get("requeued_tasks") or [])
        failed = len(recovery.get("failed_tasks") or [])
        state_label += f" | recovered(requeued={requeued}, failed={failed})"

    counts = snapshot.get("queue_counts") or {}
    queue_line = (
        f"Queue: queued={int(counts.get('queued', 0))} "
        f"running={int(counts.get('running', 0))} "
        f"done={int(counts.get('completed', 0))} "
        f"failed={int(counts.get('failed', 0))} "
        f"approval={int(counts.get('waiting_approval', 0))}"
    )

    lines = [
        f"Jarvis status: {state_label}",
        queue_line,
    ]

    preview = snapshot.get("queued_preview") or []
    if preview:
        items = [
            f"{item.get('id', '?')}: {_clip_text(item.get('goal', ''), 36)}"
            for item in preview[:2]
        ]
        if len(preview) > 2:
            items.append(f"+{len(preview) - 2} more")
        lines.append("Next queued: " + " | ".join(items))

    last_run_iso = str(snapshot.get("last_run_iso") or "never")
    last_source = str(snapshot.get("last_run_source") or "none")
    lines.append(f"Last run: {last_run_iso} ({last_source})")

    batch = snapshot.get("clip_batch") or {}
    batch_id = batch.get("batch_id")
    if batch_id:
        lines.append(
            f"Clip batch: {batch_id} status={batch.get('status', 'unknown')} "
            f"clips={int(batch.get('clips_seen', 0))} "
            f"outputs={int(batch.get('outputs', 0))}"
        )
    else:
        lines.append(f"Clip batch: {batch.get('status', 'none')}")

    stuck = snapshot.get("stuck_jobs") or []
    if not stuck:
        lines.append("Stuck jobs: none")
    else:
        stuck_parts = [
            f"{item.get('kind', 'job')}:{item.get('id', '?')}({_clip_text(item.get('reason', 'stuck'), 28)})"
            for item in stuck[:3]
        ]
        extra = f" (+{len(stuck) - 3} more)" if len(stuck) > 3 else ""
        lines.append(f"Stuck jobs ({len(stuck)}): " + "; ".join(stuck_parts) + extra)

    return "\n".join(lines[:9])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.status",
        description="Print compact Jarvis queue, last run time, and stuck job status.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Run idempotent stuck-job recovery before printing status.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON snapshot.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    recovery: dict[str, Any] | None = None
    if args.recover:
        recovery = recover_unfinished_work(cfg, run_queued=False)
    snapshot = get_resilience_snapshot(cfg)

    if args.json:
        payload: dict[str, Any] = {"snapshot": snapshot}
        if recovery is not None:
            payload["recovery"] = recovery
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(format_status(snapshot, recovery=recovery))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Human-in-the-loop approval queue for Jarvis.

HARD RULE: Nothing auto-approves, ever. Any action that posts publicly,
spends money/credits, sends a message, or uses a login writes a JSON request
into approvals/pending/ and halts until the user manually moves that file into
approvals/approved/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
import uuid

from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger

ALLOWED_ACTION_TYPES = (
    "post_public",
    "spend_money",
    "send_message",
    "use_login",
    "clean_safe_targets",
)
REDACTED_KEY_FRAGMENTS = ("password", "secret", "token", "api_key", "apikey", "credential")


@dataclass
class ApprovalDecision:
    """Result of checking the approval gate before a sensitive action."""

    approved: bool
    pending_file: Path | None = None
    approved_file: Path | None = None


def _sanitize_payload(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            lowered = str(k).lower()
            if any(frag in lowered for frag in REDACTED_KEY_FRAGMENTS):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = _sanitize_payload(v)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_payload(item) for item in value]
    return value


def request_approval(
    action_type: str,
    source: str,
    description: str,
    payload: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Write a pending approval JSON file in approvals/pending/ and return its path."""
    if action_type not in ALLOWED_ACTION_TYPES:
        raise ValueError(f"Unsupported approval action_type {action_type!r}; expected one of {ALLOWED_ACTION_TYPES}")

    config = cfg or load_config()
    ensure_runtime_dirs(config)
    logger = setup_logger("jarvis.approvals", get_path(config, "logs_dir") / "approvals.log")

    pending_dir = get_path(config, "approvals_pending_dir")
    now = datetime.now(timezone.utc)
    req_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{action_type}_{uuid.uuid4().hex[:6]}"
    req_path = pending_dir / f"{req_id}.json"

    record = {
        "id": req_id,
        "created_at": now.isoformat(),
        "status": "pending",
        "action_type": action_type,
        "source": source,
        "description": description,
        "payload": _sanitize_payload(payload or {}),
        "instructions": "Move this file into approvals/approved/ manually to approve. Jarvis never auto-approves.",
    }
    req_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info("Queued approval request %s (%s): %s", req_path.name, action_type, description)
    return req_path


def list_requests(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return sorted (path, parsed_dict) pairs for JSON files in an approval directory."""
    if not directory.is_dir():
        return []
    items: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if not path.is_file() or path.suffix.lower() != ".json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                items.append((path, data))
        except (OSError, json.JSONDecodeError):
            continue
    return items


def find_approved_request(
    action_type: str,
    *,
    match_key: str | None = None,
    match_value: Any = None,
    cfg: dict[str, Any] | None = None,
) -> Path | None:
    """Search ONLY approvals/approved/ for an unexecuted matching approval file."""
    config = cfg or load_config()
    approved_dir = get_path(config, "approvals_approved_dir")
    for path, data in list_requests(approved_dir):
        if data.get("status") == "executed":
            continue
        if data.get("action_type") != action_type:
            continue
        if match_key is not None:
            payload = data.get("payload") or {}
            if payload.get(match_key) != match_value:
                continue
        return path
    return None


def mark_approved_executed(approved_path: Path, note: str = "") -> None:
    """Mark an approved request JSON as executed so it does not run repeatedly."""
    data = json.loads(approved_path.read_text(encoding="utf-8"))
    data["status"] = "executed"
    data["executed_at"] = datetime.now(timezone.utc).isoformat()
    if note:
        data["execution_note"] = note
    approved_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def require_or_queue(
    action_type: str,
    source: str,
    description: str,
    payload: dict[str, Any] | None = None,
    *,
    match_key: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> ApprovalDecision:
    """Check approvals/approved/ for consent; otherwise queue in approvals/pending/ and block.

    HARD RULE: Never auto-approve or move files from pending/ to approved/.
    """
    config = cfg or load_config()
    clean_payload = payload or {}
    match_value = clean_payload.get(match_key) if match_key else None
    approved_file = find_approved_request(
        action_type,
        match_key=match_key,
        match_value=match_value,
        cfg=config,
    )
    if approved_file is not None:
        return ApprovalDecision(approved=True, approved_file=approved_file)

    pending_file = request_approval(
        action_type=action_type,
        source=source,
        description=description,
        payload=clean_payload,
        cfg=config,
    )
    return ApprovalDecision(approved=False, pending_file=pending_file)


def _clean_approval_id(raw_id: str) -> str:
    clean = str(raw_id or "").strip()
    if clean.endswith(".json"):
        clean = clean[:-5]
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return ""
    return clean


def _find_by_id(directory: Path, clean_id: str) -> Path | None:
    for path, data in list_requests(directory):
        if path.stem == clean_id or str(data.get("id") or "") == clean_id:
            return path
    return None


def approve_request(
    req_id: str,
    *,
    cfg: dict[str, Any] | None = None,
    actor: str = "cli",
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicitly approve a pending request (human CLI or allowlisted bot), move it, and invoke any executor."""
    from jarvis.executors import execute_approved_request
    from jarvis.safety import assert_not_stopped

    config = cfg or load_config()
    ensure_runtime_dirs(config)
    clean_id = _clean_approval_id(req_id)
    if not clean_id:
        return {"ok": False, "executed": False, "status": "invalid_id", "message": "Invalid approval id."}

    pending_dir = get_path(config, "approvals_pending_dir")
    approved_dir = get_path(config, "approvals_approved_dir")
    approved_dir.mkdir(parents=True, exist_ok=True)

    approved_path = _find_by_id(approved_dir, clean_id)
    if approved_path is not None:
        return execute_approved_request(approved_path, cfg=config, registry=registry)

    pending_path = _find_by_id(pending_dir, clean_id)
    if pending_path is None:
        return {"ok": False, "executed": False, "status": "not_found", "message": f"Pending approval not found: {clean_id}"}

    assert_not_stopped(config, f"approve {clean_id}")
    data = json.loads(pending_path.read_text(encoding="utf-8"))
    data["status"] = "approved"
    data["approved_at"] = datetime.now(timezone.utc).isoformat()
    data["approved_by"] = actor
    dest = approved_dir / pending_path.name
    tmp = approved_dir / f".{pending_path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    pending_path.unlink(missing_ok=True)
    return execute_approved_request(dest, cfg=config, registry=registry)


def reject_request(
    req_id: str,
    *,
    cfg: dict[str, Any] | None = None,
    actor: str = "cli",
) -> dict[str, Any]:
    """Explicitly reject a pending request and move it out of approvals/pending/."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    clean_id = _clean_approval_id(req_id)
    if not clean_id:
        return {"ok": False, "status": "invalid_id", "message": "Invalid approval id."}

    pending_dir = get_path(config, "approvals_pending_dir")
    pending_path = _find_by_id(pending_dir, clean_id)
    if pending_path is None:
        return {"ok": False, "status": "not_found", "message": f"Pending approval not found: {clean_id}"}

    rejected_dir = pending_dir.parent / "rejected"
    rejected_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(pending_path.read_text(encoding="utf-8"))
    data["status"] = "rejected"
    data["rejected_at"] = datetime.now(timezone.utc).isoformat()
    data["rejected_by"] = actor
    dest = rejected_dir / pending_path.name
    tmp = rejected_dir / f".{pending_path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    pending_path.unlink(missing_ok=True)
    task_id = (data.get("payload") or {}).get("task_id")
    if task_id:
        try:
            from . import queue as _task_queue
            for t in _task_queue.list(cfg=config):
                if t.get("id") == task_id and t.get("status") == "waiting_approval":
                    _task_queue.fail(
                        task_id,
                        {"reason": f"approval {clean_id} rejected by {actor}"},
                        cfg=config,
                    )
                    break
        except Exception:
            pass  # never let queue sync break rejection
    return {"ok": True, "status": "rejected", "id": clean_id, "action_type": data.get("action_type"), "message": f"Rejected {clean_id} ({data.get('action_type', 'unknown')})."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or act on Jarvis approval queue.")
    parser.add_argument("--list", action="store_true", help="List pending and approved requests.")
    parser.add_argument("--approve", metavar="ID", help="Approve a pending request ID and invoke its executor.")
    parser.add_argument("--reject", metavar="ID", help="Reject a pending request ID.")
    args = parser.parse_args(argv)

    cfg = load_config()
    ensure_runtime_dirs(cfg)
    if args.approve:
        res = approve_request(args.approve, cfg=cfg, actor="cli")
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.reject:
        res = reject_request(args.reject, cfg=cfg, actor="cli")
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    pending = list_requests(get_path(cfg, "approvals_pending_dir"))
    approved = list_requests(get_path(cfg, "approvals_approved_dir"))
    summary = {
        "pending": [{"file": p.name, "action_type": d.get("action_type"), "description": d.get("description")} for p, d in pending],
        "approved": [{"file": p.name, "status": d.get("status"), "action_type": d.get("action_type"), "description": d.get("description")} for p, d in approved],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

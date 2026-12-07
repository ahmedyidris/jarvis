"""Post-approval action executors for Jarvis.

Action types defined in jarvis/approvals.py:
- post_public  : IMPLEMENTED (safe local kit staging + posts.json not_posted registration; no auto-upload).
- spend_money  : UNIMPLEMENTED (no payment cards or billing connectors).
- send_message : UNIMPLEMENTED (no SMTP/email/DM connectors).
- use_login    : UNIMPLEMENTED (no credential store or portal login automation).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.posts import add_post, list_posts
from jarvis.safety import append_action, assert_not_stopped, redact_text, sanitize_record

ExecutorFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
UNIMPLEMENTED_ACTION_TYPES = ("spend_money", "send_message", "use_login")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(sanitize_record(payload, preserve_home=True), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _execute_post_public(record: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Stage a verified manual posting kit in data/drafts/ and register any real clip as not_posted."""
    assert_not_stopped(cfg, "executor:post_public")
    ensure_runtime_dirs(cfg)
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    req_id = str(record.get("id") or "approved_post")
    platform = str(payload.get("platform") or "unspecified").strip() or "unspecified"
    clip_raw = str(payload.get("clip_path") or payload.get("clip_name") or "").strip()

    registered_post_id: str | None = None
    resolved_clip: str | None = None
    if payload.get("clip_path"):
        clip_path = Path(str(payload["clip_path"])).expanduser().resolve()
        if not clip_path.is_file():
            raise FileNotFoundError(f"Approved clip file not found: {clip_path}")
        resolved_clip = str(clip_path)
        existing = list_posts(cfg).get("posts") or []
        norm_clip = redact_text(resolved_clip, preserve_home=True)
        match = next(
            (p for p in existing if str(p.get("clip_path") or "") == norm_clip and str(p.get("platform") or "").lower() == platform.lower()),
            None,
        )
        if match is None:
            entry = add_post(resolved_clip, platform, note=str(payload.get("caption") or record.get("description") or ""), status="not_posted", cfg=cfg)
            registered_post_id = str(entry.get("id") or "")
        else:
            registered_post_id = str(match.get("id") or "")

    kit_path = get_path(cfg, "data_dir") / "drafts" / f"{req_id}_post_kit.json"
    kit_payload = {
        "approval_id": req_id,
        "action_type": "post_public",
        "staged_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform,
        "clip": resolved_clip or clip_raw or None,
        "caption": str(payload.get("caption") or ""),
        "description": str(record.get("description") or ""),
        "post_tracker_id": registered_post_id,
        "status": "staged_manual_post",
        "note": "Approved and staged locally; upload manually (no social auto-poster enabled).",
    }
    _atomic_write_json(kit_path, kit_payload)
    append_action(
        action="executor_post_public",
        risk_level="risky",
        status="ok",
        detail={"approval_id": req_id, "kit_path": str(kit_path), "platform": platform},
        cfg=cfg,
    )
    return {
        "status": "staged_manual_post",
        "kit_path": str(kit_path),
        "post_tracker_id": registered_post_id,
        "note": f"Staged posting kit at {kit_path.name} (manual upload required).",
    }


EXECUTORS: dict[str, ExecutorFn] = {
    "post_public": _execute_post_public,
}


def execute_approved_request(
    approved_path: Path,
    *,
    cfg: dict[str, Any] | None = None,
    registry: dict[str, ExecutorFn] | None = None,
) -> dict[str, Any]:
    """Invoke the registered executor for an approved request file at most once."""
    from jarvis.approvals import mark_approved_executed

    config = cfg or load_config()
    data = json.loads(approved_path.read_text(encoding="utf-8"))
    req_id = str(data.get("id") or approved_path.stem)
    action_type = str(data.get("action_type") or "unknown").strip()
    status = str(data.get("status") or "")

    if status == "executed":
        return {
            "ok": True,
            "executed": False,
            "already_executed": True,
            "status": "already_executed",
            "id": req_id,
            "action_type": action_type,
            "approved_file": str(approved_path),
            "message": f"Already approved and executed: {req_id} (executor not run twice).",
        }

    reg = EXECUTORS if registry is None else registry
    executor = reg.get(action_type)
    if executor is None:
        data["status"] = "approved_no_executor"
        _atomic_write_json(approved_path, data)
        append_action(
            action=f"executor_{action_type}",
            risk_level="risky",
            status="no_executor",
            detail={"approval_id": req_id, "action_type": action_type},
            cfg=config,
        )
        return {
            "ok": False,
            "executed": False,
            "already_executed": False,
            "status": "no_executor",
            "id": req_id,
            "action_type": action_type,
            "approved_file": str(approved_path),
            "message": f"Approved {req_id}, but no executor is implemented for action_type '{action_type}'; nothing was executed.",
        }

    try:
        exec_res = executor(data, config)
    except Exception as exc:
        err = redact_text(str(exc))
        data["status"] = "execution_failed"
        data["execution_error"] = err
        _atomic_write_json(approved_path, data)
        append_action(
            action=f"executor_{action_type}",
            risk_level="risky",
            status="failed",
            detail={"approval_id": req_id, "error": err},
            cfg=config,
        )
        return {
            "ok": False,
            "executed": False,
            "already_executed": False,
            "status": "failed",
            "id": req_id,
            "action_type": action_type,
            "approved_file": str(approved_path),
            "error": err,
            "message": f"Approved {req_id}, but executor failed: {err}",
        }

    note = str(exec_res.get("note") or f"Executed {action_type}")
    mark_approved_executed(approved_path, note=note)
    return {
        "ok": True,
        "executed": True,
        "already_executed": False,
        "status": "executed",
        "id": req_id,
        "action_type": action_type,
        "approved_file": str(approved_path),
        "result": exec_res,
        "message": f"Approved and executed {req_id} ({action_type}): {note}",
    }

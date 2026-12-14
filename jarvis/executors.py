"""Post-approval action executors for Jarvis.

Action types defined in jarvis/approvals.py:
- post_public        : IMPLEMENTED (safe local kit staging + posts.json not_posted registration; no auto-upload).
- clean_safe_targets : IMPLEMENTED (strictly post-approval cleanup after STOP check + diagnostics re-validation).
- spend_money        : UNIMPLEMENTED (no payment cards or billing connectors).
- send_message       : UNIMPLEMENTED (no SMTP/email/DM connectors).
- use_login          : UNIMPLEMENTED (no credential store or portal login automation).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

from jarvis.companion_state import companion_state_path, has_approved_companion_action, is_offline_first
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.diagnostics import validate_cleanable_file
from jarvis.posts import add_post, list_posts
from jarvis.safety import append_action, assert_not_stopped, redact_text, sanitize_record

ExecutorFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
UNIMPLEMENTED_ACTION_TYPES = ("spend_money", "send_message", "use_login")
OUTBOUND_ACTION_TYPES = ("post_public", "spend_money", "send_message", "use_login")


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


def _execute_clean_safe_targets(record: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Delete ONLY pre-validated safe cache/temp/stale-log files after STOP & containment checks."""
    assert_not_stopped(cfg, "executor:clean_safe_targets")
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    req_id = str(record.get("id") or "approved_clean")

    raw_paths: list[str] = []
    if isinstance(payload.get("paths"), list):
        raw_paths = [str(p) for p in payload["paths"] if str(p or "").strip()]
    elif isinstance(payload.get("candidates"), list):
        raw_paths = [
            str(item.get("path"))
            for item in payload["candidates"]
            if isinstance(item, dict) and str(item.get("path") or "").strip()
        ]

    if not raw_paths:
        raise ValueError("Approval payload contains no candidate file paths to clean.")

    max_age_days = int(payload.get("max_age_days", 14))

    # Phase 1: Re-validate EVERY candidate path before touching disk.
    validated_paths: list[Path] = []
    seen: set[str] = set()
    for raw_p in raw_paths:
        checked = validate_cleanable_file(raw_p, cfg, max_age_days=max_age_days)
        key = str(checked)
        if key not in seen:
            seen.add(key)
            validated_paths.append(checked)

    # Phase 2: Delete validated regular files idempotently.
    deleted_files: list[str] = []
    already_missing = 0
    reclaimed_bytes = 0
    for target in validated_paths:
        assert_not_stopped(cfg, "executor:clean_safe_targets:unlink")
        if target.is_symlink() or not target.exists():
            already_missing += 1
            continue
        if not target.is_file():
            already_missing += 1
            continue
        size_b = int(target.stat().st_size)
        target.unlink()
        reclaimed_bytes += size_b
        deleted_files.append(redact_text(str(target), preserve_home=True))

    append_action(
        action="executor_clean_safe_targets",
        risk_level="risky",
        status="ok",
        detail={
            "approval_id": req_id,
            "deleted_count": len(deleted_files),
            "already_missing": already_missing,
            "reclaimed_bytes": reclaimed_bytes,
        },
        cfg=cfg,
    )
    return {
        "status": "cleaned",
        "deleted_count": len(deleted_files),
        "already_missing": already_missing,
        "reclaimed_bytes": reclaimed_bytes,
        "deleted_files": deleted_files,
        "note": f"Deleted {len(deleted_files)} validated target(s), reclaimed {reclaimed_bytes} bytes.",
    }


EXECUTORS: dict[str, ExecutorFn] = {
    "post_public": _execute_post_public,
    "clean_safe_targets": _execute_clean_safe_targets,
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

    if (
        executor is not None
        and action_type in OUTBOUND_ACTION_TYPES
        and companion_state_path().is_file()
        and is_offline_first()
        and not has_approved_companion_action(action_type)
    ):
        append_action(
            action=f"executor_{action_type}",
            risk_level="risky",
            status="blocked_offline_first",
            detail={"approval_id": req_id, "action_type": action_type},
            cfg=config,
        )
        return {
            "ok": False,
            "executed": False,
            "already_executed": False,
            "status": "blocked_offline_first",
            "id": req_id,
            "action_type": action_type,
            "approved_file": str(approved_path),
            "message": f"Blocked {req_id}: offline_first is enabled and '{action_type}' has no approved companion action.",
        }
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

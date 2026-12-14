"""Read-only bridge for Tauri companion state (~/.config/jarvis/companion_state.json)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def companion_state_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        root = Path(base)
    else:
        root = Path.home() / ".config"
    return root / "jarvis" / "companion_state.json"


def load_companion_state(path: Path | None = None) -> dict[str, Any]:
    target = path or companion_state_path()
    default_state: dict[str, Any] = {
        "offline_first": True,
        "require_login": False,
        "providers": [
            {"provider": "google", "connected": False, "backup_enabled": False},
            {"provider": "apple", "connected": False, "backup_enabled": False},
            {"provider": "microsoft", "connected": False, "backup_enabled": False},
        ],
        "approvals": [],
    }
    if not target.is_file():
        return default_state
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            merged = dict(default_state)
            merged.update(data)
            return merged
    except (OSError, json.JSONDecodeError):
        pass
    return default_state


def is_offline_first(path: Path | None = None) -> bool:
    st = load_companion_state(path)
    return bool(st.get("offline_first", True))


def is_provider_backup_enabled(provider: str, path: Path | None = None) -> bool:
    st = load_companion_state(path)
    name = (provider or "").strip().lower()
    for p in st.get("providers") or []:
        if isinstance(p, dict) and str(p.get("provider", "")).lower() == name:
            return bool(p.get("connected")) and bool(p.get("backup_enabled"))
    return False


def has_approved_companion_action(action: str, path: Path | None = None) -> bool:
    st = load_companion_state(path)
    wanted = (action or "").strip()
    for item in st.get("approvals") or []:
        if isinstance(item, dict) and item.get("action") == wanted and item.get("status") == "approved":
            return True
    return False


def decide_companion_approval(
    approval_id: str,
    decision: str,
    path: Path | None = None,
) -> dict[str, Any]:
    target = path or companion_state_path()
    wanted_id = (approval_id or "").strip()
    norm = (decision or "").strip().lower()
    if norm not in ("approved", "rejected"):
        return {"ok": False, "status": "invalid_decision", "error": "Decision must be approved or rejected."}
    if not wanted_id:
        return {"ok": False, "status": "invalid_id", "error": "Approval id is required."}
    st = load_companion_state(target)
    approvals = st.get("approvals")
    if not isinstance(approvals, list):
        return {"ok": False, "status": "not_found", "error": f"Companion approval '{wanted_id}' not found."}
    updated = None
    for idx, item in enumerate(approvals):
        if not isinstance(item, dict):
            continue
        cand = str(item.get("id") or f"idx_{idx}")
        if cand == wanted_id:
            item["status"] = norm
            updated = dict(item)
            break
    if updated is None:
        return {"ok": False, "status": "not_found", "error": f"Companion approval '{wanted_id}' not found."}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return {"ok": True, "status": norm, "approval": updated, "companion_state": st}


def set_companion_offline_first(enabled: bool, path: Path | None = None) -> dict[str, Any]:
    target = path or companion_state_path()
    st = load_companion_state(target)
    st["offline_first"] = bool(enabled)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return {"ok": True, "offline_first": st["offline_first"], "companion_state": st}

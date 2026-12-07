"""Public URL change watcher skill ported from jarvis-x code/watcher.js."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from jarvis.config import get_path, load_config
from jarvis.safety import assert_not_stopped, sanitize_record

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def extract_text(raw_html: str) -> str:
    """Strip scripts, styles, and markup tags into normalized text lines."""
    cleaned = _SCRIPT_STYLE_RE.sub("\n", raw_html or "")
    cleaned = _TAG_RE.sub("\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def narrow_lines(text: str, include_pattern: str | None = None) -> list[str]:
    """Optionally filter normalized lines with an include regex."""
    lines = [ln for ln in (text or "").splitlines() if ln]
    if not include_pattern:
        return lines
    rx = re.compile(include_pattern)
    return [ln for ln in lines if rx.search(ln)]


def fingerprint(lines: list[str]) -> str:
    """Return stable SHA-256 hex digest of normalized lines."""
    payload = "\n".join(lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _default_fetch_text(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis-URLWatcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def load_watchers(watchers_path: Path | None = None, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Read enabled/disabled watcher definitions from config/watchers.json."""
    config = cfg or load_config()
    path = watchers_path or (get_path(config, "jarvis_home") / "config" / "watchers.json")
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("watchers") if isinstance(raw, dict) else None
    return [w for w in (items or []) if isinstance(w, dict)]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(sanitize_record(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_watchers(
    cfg: dict[str, Any] | None = None,
    *,
    watchers: list[dict[str, Any]] | None = None,
    watchers_path: Path | None = None,
    state_path: Path | None = None,
    events_path: Path | None = None,
    fetch_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Check enabled URL watchers and report new/changed/unchanged/error digests."""
    config = cfg or load_config()
    assert_not_stopped(config, "url_watcher")

    data_dir = get_path(config, "data_dir")
    logs_dir = get_path(config, "logs_dir")
    st_path = state_path or (data_dir / "url_watch_state.json")
    ev_path = events_path or (logs_dir / "url_watch_events.jsonl")

    prior_state: dict[str, Any] = {}
    if st_path.is_file():
        try:
            loaded = json.loads(st_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior_state = loaded
        except (OSError, json.JSONDecodeError):
            prior_state = {}

    next_state = dict(prior_state)
    items = watchers if watchers is not None else load_watchers(watchers_path, config)
    fetcher = fetch_fn or _default_fetch_text
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    results: list[dict[str, Any]] = []
    changed_events: list[dict[str, Any]] = []

    for item in items:
        wid = str(item.get("id") or item.get("url") or "unnamed")
        url = str(item.get("url") or "").strip()
        if not item.get("enabled", False) or not url:
            continue
        include_rx = item.get("include")
        prev = prior_state.get(wid) if isinstance(prior_state.get(wid), dict) else None
        try:
            body = fetcher(url)
            lines = narrow_lines(extract_text(body), str(include_rx) if include_rx else None)
            digest = fingerprint(lines)
            if prev is None:
                status = "baseline"
            elif prev.get("hash") == digest:
                status = "unchanged"
            else:
                status = "changed"
            prev_lines = prev.get("lines", []) if prev else []
            added = [ln for ln in lines if ln not in prev_lines]
            removed = [ln for ln in prev_lines if ln not in lines]
            next_state[wid] = {
                "url": url,
                "hash": digest,
                "lines": lines[:200],
                "checked_at": now_iso,
            }
            res_row = {
                "id": wid,
                "url": url,
                "status": status,
                "hash": digest,
                "added": len(added),
                "removed": len(removed),
                "sample_added": added[:5],
            }
            results.append(res_row)
            if status == "changed":
                changed_events.append({"timestamp": now_iso, **res_row})
        except (urllib.error.URLError, TimeoutError, OSError, re.error, ValueError) as exc:
            # Fail closed: preserve prior hash on error so transient network failures never erase history.
            results.append({"id": wid, "url": url, "status": "error", "error": str(exc)})

    _atomic_write_json(st_path, next_state)
    if changed_events:
        ev_path.parent.mkdir(parents=True, exist_ok=True)
        with ev_path.open("a", encoding="utf-8") as fh:
            for ev in changed_events:
                fh.write(json.dumps(sanitize_record(ev)) + "\n")

    changed_n = sum(1 for r in results if r["status"] == "changed")
    baseline_n = sum(1 for r in results if r["status"] == "baseline")
    unchanged_n = sum(1 for r in results if r["status"] == "unchanged")
    err_n = sum(1 for r in results if r["status"] == "error")
    summary = f"{changed_n} changed, {unchanged_n} unchanged, {baseline_n} baseline, {err_n} failed"
    return {
        "ok": err_n == 0,
        "summary": summary,
        "checked": len(results),
        "changed": changed_n,
        "results": results,
    }


def tool_check_url_watchers(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """ToolRegistry handler for `check_url_watchers`."""
    return check_watchers(cfg)

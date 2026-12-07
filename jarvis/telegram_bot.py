"""Outbound HTTPS long-polling Telegram control surface for Jarvis (stdlib only)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import signal
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from jarvis.approvals import list_requests
from jarvis.brain import load_api_key
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.money import format_proof_ladder, get_proof_ladder
from jarvis.project_status import collect_project_status, format_project_status
from jarvis.report import format_report, generate_report
from jarvis.safety import append_action, get_stop_file, redact_text

TELEGRAM_API_BASE = "https://api.telegram.org"
_BOT_URL_RE = re.compile(r"(https?://api\.telegram\.org/bot)[^/\s]+", re.IGNORECASE)
_STOP_REQUESTED = False


class TelegramBotError(RuntimeError):
    """Raised on Telegram Bot API HTTP, transport, or configuration errors."""


def _handle_signal(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def scrub_telegram_secret(text: str, token: str = "") -> str:
    """Remove bot token and full Telegram bot URL from strings before logging or returning."""
    cleaned = _BOT_URL_RE.sub(r"\1[REDACTED]", str(text or ""))
    if token:
        cleaned = cleaned.replace(token, "[REDACTED]")
    return redact_text(cleaned)


def parse_allowed_chat_ids(raw: str | None) -> frozenset[str]:
    """Parse single or comma-separated Telegram chat IDs into an allowlist set."""
    if not raw:
        return frozenset()
    return frozenset(part.strip() for part in str(raw).split(",") if part.strip())


def load_telegram_credentials(cfg: dict[str, Any] | None = None) -> tuple[str | None, frozenset[str]]:
    """Read TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from env or ~/.config/jarvis/.env without creating files."""
    config = cfg or load_config()
    token = load_api_key("TELEGRAM_BOT_TOKEN", cfg=config, create_template=False)
    chat_raw = load_api_key("TELEGRAM_CHAT_ID", cfg=config, create_template=False)
    return token, parse_allowed_chat_ids(chat_raw)


def telegram_api_call(
    token: str,
    method: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 35.0,
    urlopen_fn: Callable[..., Any] | None = None,
) -> Any:
    """Call Telegram Bot API over outbound HTTPS POST and scrub any token from errors."""
    clean_token = str(token or "").strip()
    if not clean_token:
        raise TelegramBotError("TELEGRAM_BOT_TOKEN is not configured.")
    caller = urlopen_fn or urllib.request.urlopen
    url = f"{TELEGRAM_API_BASE}/bot{clean_token}/{method}"
    body = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "Jarvis/1.0"},
    )
    try:
        with caller(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
        except OSError:
            pass
        raise TelegramBotError(
            scrub_telegram_secret(f"HTTP {exc.code} from Telegram {method}: {err_body}", clean_token)
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise TelegramBotError(
            scrub_telegram_secret(f"Telegram {method} failed ({type(exc).__name__}): {exc}", clean_token)
        ) from None

    if not isinstance(data, dict) or not data.get("ok"):
        desc = data.get("description", "unknown API error") if isinstance(data, dict) else "invalid JSON response"
        raise TelegramBotError(scrub_telegram_secret(f"Telegram {method} error: {desc}", clean_token))
    return data.get("result")


def _clean_request_id(raw_id: str) -> str:
    clean = str(raw_id or "").strip()
    if clean.endswith(".json"):
        clean = clean[:-5]
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return ""
    return clean


def _find_pending_file(pending_dir: Path, clean_id: str) -> Path | None:
    for path, data in list_requests(pending_dir):
        if path.stem == clean_id or str(data.get("id") or "") == clean_id:
            return path
    return None


def _approve_pending(req_id: str, cfg: dict[str, Any], chat_id: str) -> str:
    clean_id = _clean_request_id(req_id)
    if not clean_id:
        return "Usage: /approve <id>"
    pending_dir = get_path(cfg, "approvals_pending_dir")
    approved_dir = get_path(cfg, "approvals_approved_dir")
    approved_dir.mkdir(parents=True, exist_ok=True)
    src = _find_pending_file(pending_dir, clean_id)
    if src is None:
        return f"Pending approval not found: {clean_id}"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["status"] = "approved"
    data["approved_at"] = datetime.now(timezone.utc).isoformat()
    data["approved_by"] = f"telegram:{chat_id}"
    dest = approved_dir / src.name
    tmp = approved_dir / f".{src.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    src.unlink(missing_ok=True)
    append_action(
        action="telegram_approve",
        risk_level="risky",
        status="ok",
        detail={"id": clean_id, "action_type": data.get("action_type"), "chat_id": chat_id},
        cfg=cfg,
    )
    return f"Approved {clean_id} ({data.get('action_type', 'unknown')}) -> {dest.name}"


def _reject_pending(req_id: str, cfg: dict[str, Any], chat_id: str) -> str:
    clean_id = _clean_request_id(req_id)
    if not clean_id:
        return "Usage: /reject <id>"
    pending_dir = get_path(cfg, "approvals_pending_dir")
    rejected_dir = pending_dir.parent / "rejected"
    rejected_dir.mkdir(parents=True, exist_ok=True)
    src = _find_pending_file(pending_dir, clean_id)
    if src is None:
        return f"Pending approval not found: {clean_id}"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["status"] = "rejected"
    data["rejected_at"] = datetime.now(timezone.utc).isoformat()
    data["rejected_by"] = f"telegram:{chat_id}"
    dest = rejected_dir / src.name
    tmp = rejected_dir / f".{src.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    src.unlink(missing_ok=True)
    append_action(
        action="telegram_reject",
        risk_level="safe_local",
        status="ok",
        detail={"id": clean_id, "action_type": data.get("action_type"), "chat_id": chat_id},
        cfg=cfg,
    )
    return f"Rejected {clean_id} ({data.get('action_type', 'unknown')})."


def dispatch_command(text: str, cfg: dict[str, Any], *, chat_id: str) -> str:
    """Execute one strictly typed control command (never shell execution)."""
    raw = str(text or "").strip()
    if not raw.startswith("/"):
        return "Allowed commands: /status, /next, /approve <id>, /reject <id>, /report, /stop, /resume"

    parts = raw.split(maxsplit=1)
    cmd = parts[0].split("@", 1)[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/status":
        st = collect_project_status(cfg, skip_tests=True, test_count_override=None)
        return format_project_status(st)
    if cmd == "/next":
        ladder = get_proof_ladder(cfg)
        pending = list_requests(get_path(cfg, "approvals_pending_dir"))
        lines = [format_proof_ladder(ladder)]
        if pending:
            lines.append(f"Pending approvals ({len(pending)}): " + ", ".join(p.stem for p, _ in pending[:5]))
        return "\n".join(lines)
    if cmd == "/report":
        return format_report(generate_report(cfg))
    if cmd == "/stop":
        stop_file = get_stop_file(cfg)
        stop_file.parent.mkdir(parents=True, exist_ok=True)
        stop_file.write_text("STOP\n", encoding="utf-8")
        append_action(action="telegram_stop", risk_level="safe_local", status="ok", detail={"chat_id": chat_id}, cfg=cfg)
        return f"STOP file created ({stop_file.name}); Jarvis halted."
    if cmd == "/resume":
        stop_file = get_stop_file(cfg)
        existed = stop_file.exists()
        if existed:
            stop_file.unlink()
        append_action(action="telegram_resume", risk_level="safe_local", status="ok", detail={"chat_id": chat_id, "removed": existed}, cfg=cfg)
        return "STOP file removed; Jarvis resumed." if existed else "STOP file was already clear."
    if cmd == "/approve":
        return _approve_pending(arg, cfg, chat_id)
    if cmd == "/reject":
        return _reject_pending(arg, cfg, chat_id)
    return "Allowed commands: /status, /next, /approve <id>, /reject <id>, /report, /stop, /resume"


def poll_once(
    cfg: dict[str, Any] | None = None,
    *,
    offset: int = 0,
    long_poll_timeout: int = 25,
    urlopen_fn: Callable[..., Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run one getUpdates call, enforce chat allowlist, handle typed commands, and send replies."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = logger or setup_logger("jarvis.telegram", get_path(config, "logs_dir") / "telegram.log")
    token, allowed_ids = load_telegram_credentials(config)
    if not token or not allowed_ids:
        raise TelegramBotError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be configured in env or ~/.config/jarvis/.env.")

    try:
        updates = telegram_api_call(
            token,
            "getUpdates",
            {"offset": offset, "timeout": long_poll_timeout, "allowed_updates": ["message"]},
            timeout=float(long_poll_timeout) + 10.0,
            urlopen_fn=urlopen_fn,
        )
    except TelegramBotError as exc:
        safe_err = scrub_telegram_secret(str(exc), token)
        log.error("Telegram poll failed: %s", safe_err)
        raise TelegramBotError(safe_err) from None

    next_offset = offset
    handled = 0
    rejected = 0
    replies: list[dict[str, str]] = []

    for upd in updates or []:
        if not isinstance(upd, dict):
            continue
        upd_id = upd.get("update_id")
        if isinstance(upd_id, int):
            next_offset = max(next_offset, upd_id + 1)
        msg = upd.get("message")
        if not isinstance(msg, dict):
            continue
        chat_id = str((msg.get("chat") or {}).get("id") or "").strip()
        text = str(msg.get("text") or "").strip()
        if not chat_id or not text:
            continue

        if chat_id not in allowed_ids:
            rejected += 1
            log.warning("Rejected Telegram command from unauthorized chat_id=%s", scrub_telegram_secret(chat_id, token))
            append_action(
                action="telegram_unauthorized_chat",
                risk_level="risky",
                status="rejected",
                detail={"chat_id": chat_id},
                cfg=config,
            )
            continue

        try:
            reply_text = dispatch_command(text, config, chat_id=chat_id)
        except Exception as exc:
            reply_text = f"Command failed: {scrub_telegram_secret(str(exc), token)}"
            log.error("Telegram command error for chat_id=%s: %s", chat_id, scrub_telegram_secret(str(exc), token))

        clean_reply = scrub_telegram_secret(reply_text, token)[:4000]
        try:
            telegram_api_call(
                token,
                "sendMessage",
                {"chat_id": chat_id, "text": clean_reply},
                timeout=15.0,
                urlopen_fn=urlopen_fn,
            )
        except TelegramBotError as exc:
            log.error("Telegram sendMessage failed: %s", scrub_telegram_secret(str(exc), token))
            raise
        handled += 1
        replies.append({"chat_id": chat_id, "text": clean_reply})

    return {"next_offset": next_offset, "handled": handled, "rejected": rejected, "replies": replies}


def run_polling_loop(
    cfg: dict[str, Any] | None = None,
    *,
    long_poll_timeout: int = 25,
    max_polls: int | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> int:
    """Run outbound HTTPS long-polling loop until SIGINT/SIGTERM or max_polls."""
    config = cfg or load_config()
    log = setup_logger("jarvis.telegram", get_path(config, "logs_dir") / "telegram.log")
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    offset = 0
    polls = 0
    while not _STOP_REQUESTED:
        try:
            res = poll_once(config, offset=offset, long_poll_timeout=long_poll_timeout, urlopen_fn=urlopen_fn, logger=log)
            offset = int(res["next_offset"])
        except TelegramBotError as exc:
            log.warning("Polling error (retrying in 5s): %s", exc)
            if max_polls is not None and polls + 1 >= max_polls:
                return 1
            time.sleep(5.0)
        polls += 1
        if max_polls is not None and polls >= max_polls:
            return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Telegram long-polling control bot (outbound HTTPS only)")
    parser.add_argument("--once", action="store_true", help="Run one getUpdates poll cycle and exit")
    parser.add_argument("--timeout", type=int, default=25, help="Long-poll timeout seconds")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.once:
        res = poll_once(cfg, long_poll_timeout=args.timeout)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    return run_polling_loop(cfg, long_poll_timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())

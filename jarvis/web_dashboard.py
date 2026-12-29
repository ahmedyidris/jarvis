"""Lightweight stdlib HTTP dashboard server & JSON control API for Jarvis.

Uses Python stdlib http.server (ThreadingHTTPServer) binding to 127.0.0.1 by default.
All mutating POST endpoints require a constant-time bearer/header token loaded from
JARVIS_DASHBOARD_TOKEN in ~/.config/jarvis/.env (and non-loopback GET /api/* routes
also enforce token auth by default). Never allows arbitrary shell execution.
"""

from __future__ import annotations
import base64

import argparse
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import signal
import socket
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from jarvis import approvals, queue as task_queue
from jarvis.brain import PLACEHOLDER_VALUES, _parse_env_var, ensure_env_template, load_api_key
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.diagnostics import scan_cleanable_targets, scan_system
from jarvis.model_router import select_model
from jarvis.project_status import collect_project_status
from jarvis.rag import RagIndex, get_rag_status
from jarvis.voice import answer_query
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    get_stop_file,
    is_pid_alive,
    is_stopped,
    redact_text,
    sanitize_record,
)
from jarvis.companion_state import decide_companion_approval, load_companion_state, set_companion_offline_first, load_ui_prefs, set_ui_prefs

DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8765
MAX_REQUEST_BODY_BYTES = 65_536
MAX_AUDIO_BODY_BYTES = 4 * 1024 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_ROUTES: dict[str, tuple[str, str, dict[str, str]]] = {
    "/": ("index.html", "text/html; charset=utf-8", {"Cache-Control": "no-cache"}),
    "/index.html": ("index.html", "text/html; charset=utf-8", {"Cache-Control": "no-cache"}),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json; charset=utf-8", {"Cache-Control": "public, max-age=300"}),
    "/sw.js": ("sw.js", "application/javascript; charset=utf-8", {"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"}),
    "/icon.svg": ("icon.svg", "image/svg+xml; charset=utf-8", {"Cache-Control": "public, max-age=3600"}),
    "/icon-192.png": ("icon-192.png", "image/png", {"Cache-Control": "public, max-age=3600"}),
    "/icon-512.png": ("icon-512.png", "image/png", {"Cache-Control": "public, max-age=3600"}),
    "/companion": ("companion.html", "text/html; charset=utf-8", {"Cache-Control": "no-cache"}),
}


def _dashboard_cfg(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    raw = config.get("dashboard")
    return dict(raw) if isinstance(raw, dict) else {}


def _is_loopback(host: str) -> bool:
    return str(host or "").strip().lower() in LOOPBACK_HOSTS


def load_dashboard_token(cfg: dict[str, Any] | None = None, *, logger: logging.Logger | None = None) -> str | None:
    """Return JARVIS_DASHBOARD_TOKEN from environment or ~/.config/jarvis/.env without mutating disk."""
    return load_api_key("JARVIS_DASHBOARD_TOKEN", cfg=cfg, logger=logger, create_template=False)


def ensure_dashboard_token(cfg: dict[str, Any] | None = None, *, logger: logging.Logger | None = None) -> str:
    """Load JARVIS_DASHBOARD_TOKEN or generate and persist one atomically with mode 0600."""
    config = cfg or load_config()
    existing = load_dashboard_token(config, logger=logger)
    if existing:
        return existing

    env_path = get_path(config, "env_file")
    ensure_env_template(env_path)
    token = f"jdb_{secrets.token_urlsafe(24)}"

    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    filtered = [
        ln
        for ln in lines
        if not ln.strip().startswith("JARVIS_DASHBOARD_TOKEN=")
        and not ln.strip().startswith("# JARVIS_DASHBOARD_TOKEN=")
    ]
    filtered.append(f"JARVIS_DASHBOARD_TOKEN={token}")
    content = "\n".join(filtered).rstrip() + "\n"

    tmp = env_path.with_name(f".{env_path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, env_path)
    if logger:
        logger.info("Initialized JARVIS_DASHBOARD_TOKEN in %s", env_path)
    return token


def _pid_is_dashboard(pid: int) -> bool:
    if os.name != "nt":
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.is_file():
            try:
                cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                return "jarvis.web_dashboard" in cmd
            except OSError:
                return False
        if Path("/proc").is_dir():
            return False
    return is_pid_alive(pid)


def get_dashboard_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return non-secret runtime metadata for the local dashboard daemon."""
    config = cfg or load_config()
    dcfg = _dashboard_cfg(config)
    host = str(dcfg.get("host") or DEFAULT_DASHBOARD_HOST).strip() or DEFAULT_DASHBOARD_HOST
    port = int(dcfg.get("port") or DEFAULT_DASHBOARD_PORT)
    pid_path = get_path(config, "data_dir") / "dashboard.pid"
    state_path = get_path(config, "data_dir") / "dashboard_state.json"

    running = False
    pid: int | None = None
    if pid_path.is_file():
        raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw.isdigit():
            cand = int(raw)
            if _pid_is_dashboard(cand):
                running = True
                pid = cand

    if state_path.is_file() and running:
        try:
            meta = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                host = str(meta.get("host") or host)
                port = int(meta.get("port") or port)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    return {
        "enabled": bool(dcfg.get("enabled", False)),
        "running": running,
        "pid": pid,
        "host": host,
        "port": port,
        "url": f"http://{display_host}:{port}/",
        "token_configured": bool(load_dashboard_token(config)),
    }


def format_dashboard_status_line(dashboard_status: dict[str, Any] | None) -> str:
    """Format compact single-line dashboard status for ./jarvis-status."""
    st = dashboard_status or {}
    url = str(st.get("url") or f"http://{DEFAULT_DASHBOARD_HOST}:{DEFAULT_DASHBOARD_PORT}/")
    if st.get("running"):
        return f"Dashboard: running (PID {st.get('pid')}) at {url}"
    return f"Dashboard: stopped ({url})"


def _collect_tasks_payload(cfg: dict[str, Any]) -> dict[str, Any]:
    all_tasks = task_queue.list(cfg=cfg)
    sm_db = get_path(cfg, "data_dir") / "tasks.db"
    sm = None
    if sm_db.exists():
        try:
            from jarvis.statemachine import TaskStateMachine
            sm = TaskStateMachine(sm_db)
        except Exception:
            sm = None
    display_tasks: list[dict[str, Any]] = []
    for item in all_tasks:
        row = dict(item)
        sm_id = row.get("bridged_sm_id")
        if row.get("status") == "bridged" and sm is not None and sm_id:
            try:
                sm_task = sm.get_task(str(sm_id))
            except Exception:
                sm_task = None
            if sm_task:
                sm_state = str(sm_task.get("state") or "")
                row["sm_state"] = sm_state
                if sm_state == "done":
                    row["status"] = "completed"
                    if sm_task.get("result"):
                        row["result"] = sm_task.get("result")
                elif sm_state in ("failed", "abandoned"):
                    row["status"] = "failed"
                    if sm_task.get("result"):
                        row["result"] = sm_task.get("result")
        display_tasks.append(row)
    queued = [t for t in display_tasks if t.get("status") in ("queued", "running", "bridged")]
    recent = [t for t in display_tasks if t.get("status") in ("completed", "failed")][-20:]
    recent.reverse()

    pending_dir = get_path(cfg, "approvals_pending_dir")
    approved_dir = get_path(cfg, "approvals_approved_dir")

    waiting_approvals: list[dict[str, Any]] = []
    for path, data in approvals.list_requests(pending_dir):
        waiting_approvals.append(
            {
                "id": str(data.get("id") or path.stem),
                "action_type": str(data.get("action_type") or "unknown"),
                "source": str(data.get("source") or ""),
                "description": str(data.get("description") or ""),
                "created_at": str(data.get("created_at") or ""),
                "status": str(data.get("status") or "pending"),
                "payload": sanitize_record(data.get("payload") or {}, preserve_home=True),
            }
        )

    recent_approved: list[dict[str, Any]] = []
    for path, data in approvals.list_requests(approved_dir)[-10:]:
        recent_approved.append(
            {
                "id": str(data.get("id") or path.stem),
                "action_type": str(data.get("action_type") or "unknown"),
                "status": str(data.get("status") or "approved"),
                "approved_at": data.get("approved_at"),
                "approved_by": data.get("approved_by"),
                "execution_note": data.get("execution_note") or data.get("execution_error"),
            }
        )
    recent_approved.reverse()

    return sanitize_record(
        {
            "ok": True,
            "queued": queued,
            "recent": recent,
            "waiting_approvals": waiting_approvals,
            "recent_approved": recent_approved,
        },
        preserve_home=True,
    )


def _extract_token(headers: Any) -> str:
    auth = str(headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return str(headers.get("X-Jarvis-Token") or "").strip()


class DashboardServer(ThreadingHTTPServer):
    """Lightweight threaded HTTP server carrying Jarvis runtime config and token."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        cfg: dict[str, Any],
        token: str,
        logger: logging.Logger,
        require_get_auth_non_loopback: bool = True,
    ) -> None:
        self.cfg = cfg
        self.dashboard_token = token
        self.logger = logger
        self.bind_host = server_address[0]
        self.is_loopback = _is_loopback(self.bind_host)
        self.require_get_auth_non_loopback = require_get_auth_non_loopback
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        super().__init__(server_address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Jarvis dashboard JSON API."""

    protocol_version = "HTTP/1.1"
    server: DashboardServer

    def log_message(self, format: str, *args: Any) -> None:
        try:
            rendered = format % args if args else str(format)
        except Exception:
            rendered = str(format)
        self.server.logger.info("HTTP %s %s", self.client_address[0], redact_text(rendered))

    def _send_cors_headers(self) -> None:
        origin = (self.headers.get("Origin") or "").strip()
        allow_origin = ""
        if origin in ("http://tauri.localhost", "https://tauri.localhost", "tauri://localhost") or origin.startswith(("http://127.0.0.1", "http://localhost")):
            allow_origin = origin
        elif not origin:
            allow_origin = "*"
        if allow_origin:
            self.send_header("Access-Control-Allow-Origin", allow_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_json(self, code: int, payload: Any) -> None:
        clean = sanitize_record(payload, preserve_home=True)
        raw = (json.dumps(clean, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _send_static(self, code: int, content_type: str, raw: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for hk, hv in (extra_headers or {}).items():
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(raw)

    def _is_authorized(self) -> bool:
        expected = self.server.dashboard_token
        if not expected or expected.lower() in PLACEHOLDER_VALUES:
            return False
        provided = _extract_token(self.headers)
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def _require_auth(self) -> bool:
        if self._is_authorized():
            return True
        self.server.logger.warning("Rejected unauthorized %s %s", self.command, urlparse(self.path).path)
        self._send_json(401, {"ok": False, "error": "unauthorized", "message": "Missing or invalid bearer token."})
        return False

    def _read_json_body(self) -> tuple[dict[str, Any] | None, int, str | None]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}, 200, None
        try:
            length = int(raw_len)
        except ValueError:
            return None, 400, "Invalid Content-Length header."
        max_bytes = MAX_AUDIO_BODY_BYTES if urlparse(self.path).path == "/api/voice/transcribe" else MAX_REQUEST_BODY_BYTES
        if length < 0 or length > max_bytes:
            return None, 413 if length > max_bytes else 400, "Request body exceeds maximum size."
        if length == 0:
            return {}, 200, None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, 400, "Malformed JSON request body."
        if not isinstance(parsed, dict):
            return None, 400, "JSON body must be an object."
        return parsed, 200, None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in STATIC_ROUTES:
            fname, ctype, extra_h = STATIC_ROUTES[path]
            fpath = STATIC_DIR / fname
            if not fpath.is_file():
                self._send_json(404, {"ok": False, "error": "static_asset_missing"})
                return
            self._send_static(200, ctype, fpath.read_bytes(), extra_headers=extra_h)
            return

        if path.startswith("/api/") and (not self.server.is_loopback and self.server.require_get_auth_non_loopback):
            if not self._require_auth():
                return

        if path == "/api/ui_prefs":
            self._send_json(200, {"ok": True, **load_ui_prefs()})
            return

        if path == "/api/brain_order":
            c = self.server.cfg.get("brain") or {}
            order = list(c.get("provider_order") or [])
            self._send_json(200, {"ok": True, "order": order})
            return

        if path == "/api/openrouter/models":
            import urllib.request
            qs = parse_qs(parsed.query)
            only_unc = str((qs.get("uncensored") or ["0"])[0]).lower() in ("1", "true", "yes")
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/models",
                    headers={"User-Agent": "Jarvis/1.0"},
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                free = [m for m in data.get("data", []) if ":free" in (m.get("id") or "")]
                if only_unc:
                    free = [
                        m for m in free
                        if any(k in ((m.get("id") or "") + " " + (m.get("name") or "")).lower()
                               for k in ("uncens", "abliter", "dolphin", "unfiltered"))
                    ]
                items = [{"id": m.get("id"), "name": m.get("name") or m.get("id")} for m in free[:40]]
                self._send_json(200, {"ok": True, "count": len(items), "models": items})
            except Exception as exc:
                self._send_json(502, {"ok": False, "error": str(exc), "models": []})
            return

        if path == "/api/status":
            st = collect_project_status(
                self.server.cfg,
                skip_tests=True,
                collect_tests_fn=lambda _r: None,
            )
            st["dashboard"] = get_dashboard_status(self.server.cfg)
            st["dashboard"]["listening_port"] = self.server.server_port
            st["ok"] = True
            self._send_json(200, st)
            return

        if path == "/api/tasks":
            self._send_json(200, _collect_tasks_payload(self.server.cfg))
            return

        if path == "/api/memory":
            qs = parse_qs(parsed.query)
            query = str((qs.get("q") or [""])[0] or "").strip()
            raw_limit = (qs.get("limit") or ["5"])[0]
            try:
                limit = max(1, min(20, int(raw_limit)))
            except ValueError:
                limit = 5
            idx = RagIndex(self.server.cfg)
            if get_rag_status(self.server.cfg).get("chunks_total", 0) == 0:
                idx.index(embed=False)
            hits = idx.search(query, limit=limit, allow_ollama=bool(query), log_retrieval=True)
            stats = idx.get_stats()
            mode = hits[0].get("retrieval_mode") if hits else stats.get("mode", "fts5_only")
            self._send_json(
                200,
                {
                    "ok": True,
                    "query": query,
                    "mode": mode,
                    "stats": stats,
                    "hits": hits,
                },
            )
            return

        if path == "/api/diagnostics":
            qs = parse_qs(parsed.query)
            include_clean = str((qs.get("clean") or [""])[0] or "").strip().lower() in ("1", "true", "yes")
            report = scan_system(self.server.cfg)
            if include_clean:
                try:
                    report["clean_dry_run"] = scan_cleanable_targets(self.server.cfg)
                except KillSwitchActiveError as exc:
                    report["clean_dry_run"] = {
                        "ok": False,
                        "dry_run": True,
                        "deleted": 0,
                        "status": "stopped",
                        "error": redact_text(str(exc), preserve_home=True),
                    }
            self._send_json(200, report)
            return

        if path == "/api/companion_state":
            self._send_json(200, {"ok": True, "companion_state": load_companion_state()})
            return

        if path == "/api/router":
            qs = parse_qs(parsed.query)
            task_type = str((qs.get("task") or ["chat"])[0] or "chat").strip()
            probe_raw = str((qs.get("probe") or ["true"])[0] or "true").strip().lower()
            probe_ollama = probe_raw not in ("0", "false", "no")
            decision = select_model(
                task_type=task_type,
                config=self.server.cfg,
                probe_ollama=probe_ollama,
            )
            self._send_json(200, decision)
            return

        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if not self._require_auth():
            return

        body, err_code, err_msg = self._read_json_body()
        if body is None:
            self._send_json(err_code, {"ok": False, "error": err_msg})
            return

        cfg = self.server.cfg

        if path == "/api/brain_order":
            raw = body.get("order")
            valid = ("groq", "gemini", "openrouter", "local")
            if not isinstance(raw, list) or not raw:
                self._send_json(400, {"ok": False, "error": "order must be non-empty list"}); return
            clean = [p for p in raw if isinstance(p, str) and p in valid]
            if len(clean) != len(raw):
                self._send_json(400, {"ok": False, "error": "unknown provider"}); return
            try:
                cpath = Path(str(self.server.cfg.get("_config_path") or ""))
                if not cpath.is_file():
                    self._send_json(500, {"ok": False, "error": "config path unknown"}); return
                c = json.loads(cpath.read_text(encoding="utf-8"))
                c.setdefault("brain", {})["provider_order"] = clean
                cpath.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
                self.server.cfg.setdefault("brain", {})["provider_order"] = clean
                self._send_json(200, {"ok": True, "order": clean})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if path == "/api/ui_prefs":
            res = set_ui_prefs(
                language=(str(body.get("language")).lower() if body.get("language") is not None else None),
                tasks_dock=(str(body.get("tasks_dock")) if body.get("tasks_dock") is not None else None),
                tasks_closed=(bool(body.get("tasks_closed")) if body.get("tasks_closed") is not None else None),
            )
            append_action(action="ui_prefs_update", risk_level="safe_local",
                          status="ok" if res.get("ok") else "error", detail={k: res.get(k) for k in ("language","tasks_dock","tasks_closed")}, cfg=cfg)
            self._send_json(200 if res.get("ok") else 400, res)
            return

        if path == "/api/tasks":
            raw_text = str(body.get("text") or body.get("goal") or "").strip()
            if not raw_text:
                self._send_json(400, {"ok": False, "error": "Task text is required."})
                return
            if len(raw_text) > 1000:
                self._send_json(400, {"ok": False, "error": "Task text exceeds 1000 characters."})
                return
            task = task_queue.add(raw_text, cfg=cfg)
            try:
                from jarvis.statemachine import TaskStateMachine
                sm_db = get_path(cfg, "data_dir") / "tasks.db"
                sm_row = TaskStateMachine(sm_db).create_task(
                    raw_text,
                    reason=f"dashboard_enqueue:{task['id']}",
                )
                task_queue.mark_bridged(task["id"], sm_row["id"], cfg=cfg)
            except Exception as exc:
                self.server.logger.warning("TaskStateMachine mirror failed for %s: %s", task.get("id"), exc)
            append_action(
                action="dashboard_enqueue",
                risk_level="safe_local",
                status="ok",
                detail={"task_id": task["id"]},
                cfg=cfg,
            )
            self._send_json(201, {"ok": True, "task": task})
            return

        if path == "/api/approve":
            req_id = str(body.get("id") or "").strip()
            if not req_id:
                self._send_json(400, {"ok": False, "error": "Approval id is required."})
                return
            try:
                res = approvals.approve_request(req_id, cfg=cfg, actor="dashboard")
            except KillSwitchActiveError as exc:
                self._send_json(409, {"ok": False, "executed": False, "status": "stopped", "error": redact_text(str(exc)), "message": redact_text(str(exc))})
                return
            status_tag = res.get("status")
            code = 404 if status_tag == "not_found" else (400 if status_tag == "invalid_id" else 200)
            self._send_json(code, res)
            return

        if path == "/api/reject":
            req_id = str(body.get("id") or "").strip()
            if not req_id:
                self._send_json(400, {"ok": False, "error": "Approval id is required."})
                return
            res = approvals.reject_request(req_id, cfg=cfg, actor="dashboard")
            status_tag = res.get("status")
            code = 404 if status_tag == "not_found" else (400 if status_tag == "invalid_id" else 200)
            self._send_json(code, res)
            return

        if path == "/api/companion_state/decide":
            app_id = str(body.get("id") or "").strip()
            decision = str(body.get("decision") or "").strip().lower()
            res = decide_companion_approval(app_id, decision)
            status_tag = res.get("status")
            if res.get("ok"):
                append_action(
                    action=f"companion_approval_{decision}",
                    risk_level="safe_local",
                    status="ok",
                    detail={"id": app_id, "decision": decision},
                    cfg=cfg,
                )
            code = 404 if status_tag == "not_found" else (400 if not res.get("ok") else 200)
            self._send_json(code, res)
            return

        if path == "/api/companion_state/offline_first":
            if "enabled" not in body or not isinstance(body.get("enabled"), bool):
                self._send_json(400, {"ok": False, "error": "Boolean 'enabled' field is required."})
                return
            enabled = bool(body["enabled"])
            res = set_companion_offline_first(enabled)
            append_action(
                action="companion_offline_first",
                risk_level="safe_local",
                status="ok",
                detail={"offline_first": enabled},
                cfg=cfg,
            )
            self._send_json(200, res)
            return

        if path == "/api/stop":
            stop_file = get_stop_file(cfg)
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            stop_file.write_text(f"STOP requested via web dashboard at {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")
            append_action(action="dashboard_stop", risk_level="safe_local", status="ok", detail={"stop_file": str(stop_file)}, cfg=cfg)
            self._send_json(200, {"ok": True, "stopped": is_stopped(cfg), "stop_file": str(stop_file)})
            return

        if path == "/api/resume":
            stop_file = get_stop_file(cfg)
            stop_file.unlink(missing_ok=True)
            append_action(action="dashboard_resume", risk_level="safe_local", status="ok", detail={"stop_file": str(stop_file)}, cfg=cfg)
            self._send_json(200, {"ok": True, "stopped": is_stopped(cfg), "stop_file": str(stop_file)})
            return

        if path == "/api/diagnostics/bundle":
            from jarvis.diagnostics import export_diagnostic_bundle, inspect_diagnostic_bundle
            b = export_diagnostic_bundle(cfg=cfg); ins = inspect_diagnostic_bundle(b["bundle_path"], cfg=cfg)
            self._send_json(200, {"ok": True, "bundle": b, "inspect": ins}); return

        if path == "/api/voice/transcribe":
            from jarvis.bilingual_voice import transcribe_b64_payload
            c, p = transcribe_b64_payload(body, cfg)
            self._send_json(c, p); return

        if path == "/api/voice/tts":
            raw_text = str(body.get("text") or "").strip()
            if not raw_text:
                self._send_json(400, {"ok": False, "error": "Text is required for TTS."})
                return
            if len(raw_text) > 1000:
                self._send_json(400, {"ok": False, "error": "TTS text exceeds 1000 characters."})
                return
            lang = str(body.get("language") or "").strip() or None
            voice_choice = str(body.get("voice") or "").strip()
            req_cfg = cfg
            piper_override = None
            v_cfg = dict(cfg.get("voice") or {})
            if voice_choice == "ahmed-clone-ar":
                lang = "ar"
                v_cfg["chatterbox_enabled"] = True
                v_cfg["egtts_enabled"] = False
                v_cfg["strict_clone"] = True
            elif voice_choice in ("ar-EG-SalmaNeural", "ar-EG-ShakirNeural", "ar-SA-HamedNeural"):
                lang = "ar"
                piper_override = voice_choice
            elif voice_choice.startswith("ar_"):
                lang = "ar"
                v_cfg["chatterbox_enabled"] = False
                v_cfg["egtts_enabled"] = False
                v_cfg["piper_arabic_voice"] = voice_choice
                piper_override = voice_choice
            elif voice_choice and voice_choice != "auto":
                v_cfg["kokoro_voice"] = voice_choice
            req_cfg = {**cfg, "voice": v_cfg}
            try:
                from jarvis.voice import synthesize_speech

                audio_dir = get_path(cfg, "data_dir") / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                wav_out = audio_dir / f"tts_{stamp}.wav"
                tts_res = synthesize_speech(
                    raw_text,
                    wav_out,
                    req_cfg,
                    voice_override=piper_override,
                    language=lang,
                )
                audio_b64 = ""
                wav_bytes = 0
                wav_path = tts_res.get("wav_path")
                if tts_res.get("ok") and wav_path:
                    p = Path(str(wav_path))
                    if p.is_file():
                        raw_bytes = p.read_bytes()
                        wav_bytes = len(raw_bytes)
                        audio_b64 = base64.b64encode(raw_bytes).decode("ascii")
                        tts_res["wav_bytes"] = wav_bytes
                self.server.logger.info(
                    "voice/tts ok=%s engine=%s voice=%s wav_bytes=%d audio_b64_len=%d reason=%s",
                    bool(tts_res.get("ok")),
                    tts_res.get("engine"),
                    tts_res.get("voice") or voice_choice or "auto",
                    wav_bytes,
                    len(audio_b64),
                    redact_text(str(tts_res.get("reason") or ""))[:160],
                )
                out_p: dict[str, Any] = {
                    "ok": bool(tts_res.get("ok")),
                    "tts": tts_res,
                    "engine": tts_res.get("engine"),
                    "voice": tts_res.get("voice"),
                    "wav_bytes": wav_bytes,
                }
                if audio_b64:
                    out_p["audio_b64"] = audio_b64
                    out_p["audio_mime"] = "audio/wav"
                else:
                    out_p["error"] = str(tts_res.get("reason") or "TTS failed.")
                self._send_json(200 if out_p["ok"] else 502, out_p)
            except KillSwitchActiveError as exc:
                self._send_json(409, {"ok": False, "status": "stopped", "error": redact_text(str(exc))})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": redact_text(str(exc))})
            return

        if path == "/api/voice/ask":
            raw_text = str(body.get("text") or body.get("query") or "").strip()
            if not raw_text:
                self._send_json(400, {"ok": False, "error": "Please say or type a message."})
                return
            if len(raw_text) > 1000:
                self._send_json(400, {"ok": False, "error": "Message exceeds 1000 characters."})
                return
            lang = str(body.get("language") or "").strip() or None
            voice_choice = str(body.get("voice") or "").strip()
            want_tts = bool(body.get("speak", True))
            want_server_play = bool(body.get("play", False))
            req_cfg = cfg
            piper_override = None
            if voice_choice and voice_choice != "auto":
                v_cfg = dict(cfg.get("voice") or {})
                if voice_choice == "ahmed-clone-ar":
                    lang = "ar"
                    v_cfg["chatterbox_enabled"] = True
                    v_cfg["egtts_enabled"] = False
                    v_cfg["strict_clone"] = True
                elif voice_choice in ("ar-EG-SalmaNeural", "ar-EG-ShakirNeural", "ar-SA-HamedNeural"):
                    lang = "ar"
                    piper_override = voice_choice
                elif voice_choice.startswith("ar_"):
                    lang = "ar"
                    v_cfg["chatterbox_enabled"] = False
                    v_cfg["egtts_enabled"] = False
                    v_cfg["piper_arabic_voice"] = voice_choice
                    piper_override = voice_choice
                else:
                    v_cfg["kokoro_voice"] = voice_choice
                req_cfg = {**cfg, "voice": v_cfg}
            try:
                res = answer_query(raw_text, cfg=req_cfg, speak=want_tts, play=False, language=lang)
                if piper_override and isinstance(res, dict):
                    # Ensure explicit Arabic Piper voice selection is honored when chatterbox/egtts are bypassed
                    from jarvis.voice import synthesize_speech
                    if want_tts and res.get("reply"):
                        wav_out = Path(cfg.get("audio_dir") or (get_path(cfg, "data_dir") / "audio")) / "selected_ar_voice.wav"
                        tts_alt = synthesize_speech(res["reply"], wav_out, req_cfg, voice_override=piper_override, language="ar")
                        if tts_alt.get("ok"):
                            res["tts"] = tts_alt
                wav_bytes = 0
                wav_path = (res.get("tts") or {}).get("wav_path")
                if want_tts and wav_path:
                    p = Path(wav_path)
                    if p.is_file():
                        raw_bytes = p.read_bytes()
                        wav_bytes = len(raw_bytes)
                        res["audio_b64"] = base64.b64encode(raw_bytes).decode("ascii")
                        res["audio_mime"] = "audio/wav"
                        if isinstance(res.get("tts"), dict):
                            res["tts"]["wav_bytes"] = wav_bytes
                        if want_server_play:
                            try:
                                import shutil, subprocess, threading
                                if shutil.which("paplay"):
                                    proc = subprocess.Popen(
                                        ["paplay", str(p)],
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        start_new_session=True,
                                    )
                                    threading.Thread(target=proc.wait, daemon=True).start()
                                    res["playback"] = {"played": True, "engine": "paplay"}
                            except Exception as _pe:
                                self.server.logger.warning("paplay fallback failed: %s", _pe)
                try:
                    _tts = res.get("tts") or {}
                    self.server.logger.info(
                        "voice/ask tts ok=%s engine=%s voice=%s wav=%s wav_bytes=%d audio_b64_len=%d reason=%s",
                        bool(_tts.get("ok")),
                        _tts.get("engine"),
                        _tts.get("voice") or voice_choice or "auto",
                        _tts.get("wav_path") or "",
                        wav_bytes,
                        len(res.get("audio_b64") or ""),
                        redact_text(str(_tts.get("reason") or ""))[:160],
                    )
                    self.server.logger.info(
                        "voice/ask reply provider=%s model=%s ok=%s source=%s error=%s",
                        (res.get("provider") or res.get("source") or "?"),
                        (res.get("model") or res.get("source") or "?"),
                        bool(res.get("ok")),
                        res.get("source") or "?",
                        redact_text(str(res.get("error") or ""))[:200],
                    )
                except Exception:
                    pass
                self._send_json(200 if res.get("ok") else 400, res)
            except KillSwitchActiveError as exc:
                self._send_json(409, {"ok": False, "status": "stopped", "error": redact_text(str(exc))})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": redact_text(str(exc))})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


def create_dashboard_server(
    cfg: dict[str, Any] | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    token: str | None = None,
    auto_generate_token: bool = False,
    logger: logging.Logger | None = None,
) -> DashboardServer:
    """Create a configured stdlib ThreadedHTTPServer for Jarvis dashboard API."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = logger or setup_logger("jarvis.dashboard", get_path(config, "logs_dir") / "dashboard.log")
    dcfg = _dashboard_cfg(config)
    bind_host = str(host if host is not None else dcfg.get("host", DEFAULT_DASHBOARD_HOST)).strip() or DEFAULT_DASHBOARD_HOST
    bind_port = int(port if port is not None else dcfg.get("port", DEFAULT_DASHBOARD_PORT))
    require_get = bool(dcfg.get("require_token_on_get_non_loopback", True))

    active_token = token
    if not active_token:
        active_token = ensure_dashboard_token(config, logger=log) if auto_generate_token else load_dashboard_token(config, logger=log)
    if not active_token:
        active_token = f"jdb_{secrets.token_urlsafe(24)}"

    return DashboardServer(
        (bind_host, bind_port),
        cfg=config,
        token=active_token,
        logger=log,
        require_get_auth_non_loopback=require_get,
    )


def serve_dashboard(
    cfg: dict[str, Any] | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    auto_generate_token: bool = True,
) -> int:
    """Run the dashboard server forever until interrupted."""
    config = cfg or load_config()
    _dcfg = (cfg or {}).get("dashboard") or {}
    _h = host or str(_dcfg.get("host") or "127.0.0.1")
    _p = int(_dcfg.get("port") or 8765) if port is None else int(port)
    if _p != 0:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
                _s.settimeout(0.2)
                if _s.connect_ex((_h, _p)) == 0:
                    print(f"Dashboard already running on http://{_h}:{_p}/")
                    return 1
        except OSError:
            pass

    server = create_dashboard_server(
        config,
        host=host,
        port=port,
        auto_generate_token=auto_generate_token,
    )
    state_path = get_path(config, "data_dir") / "dashboard_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps({"host": server.bind_host, "port": server.server_port, "started_at": server.started_at}, indent=2) + "\n",
        encoding="utf-8",
    )
    server.logger.info("Jarvis web dashboard listening on http://%s:%d/", server.bind_host, server.server_port)

    prev_term = None
    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is not None and threading.current_thread() is threading.main_thread():
        def _stop_on_signal(*_args: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()
        prev_term = signal.signal(sigterm, _stop_on_signal)

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if prev_term is not None and sigterm is not None:
            signal.signal(sigterm, prev_term)
        state_path.unlink(missing_ok=True)
        server.shutdown()
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Lightweight Local Web Dashboard")
    parser.add_argument("--host", default=None, help="Bind host (default from config.json: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from config.json: 8765)")
    parser.add_argument("--status", action="store_true", help="Print dashboard runtime status JSON")
    parser.add_argument("--status-line", action="store_true", help="Print single-line dashboard status")
    parser.add_argument("--init-token", action="store_true", help="Ensure JARVIS_DASHBOARD_TOKEN exists without printing it")
    parser.add_argument("--print-url", action="store_true", help="Print authenticated /companion URL and exit")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.print_url:
        cfg = load_config()
        tok = ensure_dashboard_token(cfg)
        dcfg = _dashboard_cfg(cfg)
        h = args.host or str(dcfg.get("host") or DEFAULT_DASHBOARD_HOST)
        pt = int(dcfg.get("port") or DEFAULT_DASHBOARD_PORT) if args.port is None else int(args.port)
        print(f"http://{h}:{pt}/companion#token={tok}")
        return 0
    if args.init_token:
        log = setup_logger("jarvis.dashboard", get_path(cfg, "logs_dir") / "dashboard.log")
        ensure_dashboard_token(cfg, logger=log)
        print(json.dumps({"ok": True, "env_file": redact_text(str(get_path(cfg, "env_file")), preserve_home=True)}))
        return 0
    if args.status_line:
        print(format_dashboard_status_line(get_dashboard_status(cfg)))
        return 0
    if args.status:
        print(json.dumps(get_dashboard_status(cfg), indent=2))
        return 0
    return serve_dashboard(cfg, host=args.host, port=args.port, auto_generate_token=True)


if __name__ == "__main__":
    raise SystemExit(main())

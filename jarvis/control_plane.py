from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from jarvis.safety import atomic_write_json, file_lock, is_stopped, redact_text


@dataclass
class ControlPlaneStore:
    state_path: Path
    stop_file: Path
    heartbeat_interval_sec: int = 15
    lock: threading.RLock = field(default_factory=threading.RLock)
    state: dict[str, Any] = field(
        default_factory=lambda: {
            "agents": {},
            "tokens": {},
            "leases_queue": [],
            "active_leases": {},
            "idempotency": {},
        }
    )

    def load_or_init(self) -> None:
        with file_lock(self.state_path):
            if self.state_path.exists():
                self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            else:
                self._persist_locked()

    def _persist_locked(self) -> None:
        atomic_write_json(self.state_path, self.state, secret_mode=True)

    def _auth_agent(self, headers: dict[str, str]) -> str | None:
        auth = headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            return None
        token = auth.split(" ", 1)[1].strip()
        return self.state["tokens"].get(token)


def make_handler(store: ControlPlaneStore):
    class _ControlPlaneHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any] | None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if code != 204 and payload is not None:
                safe_payload = json.loads(redact_text(json.dumps(payload)))
                self.wfile.write(json.dumps(safe_payload).encode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            if is_stopped(store.stop_file):
                self._send_json(503, {"error": "stop_engaged"})
                return

            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid_json"})
                return

            headers = {k.lower(): v for k, v in self.headers.items()}
            path = urlparse(self.path).path

            with store.lock, file_lock(store.state_path):
                if is_stopped(store.stop_file):
                    self._send_json(503, {"error": "stop_engaged"})
                    return

                if path == "/v1/agents/enroll":
                    agent_id = str(body.get("agent_id") or "").strip()
                    if not agent_id:
                        self._send_json(400, {"error": "missing_agent_id"})
                        return
                    token = f"jwt_cp_{agent_id}_{len(store.state['tokens']) + 1}"
                    store.state["agents"][agent_id] = {
                        "agent_id": agent_id,
                        "tenant_id": "tenant-local",
                        "enrolled_at": datetime.now(timezone.utc).isoformat(),
                    }
                    store.state["tokens"][token] = agent_id
                    store._persist_locked()
                    self._send_json(
                        201,
                        {
                            "agent_id": agent_id,
                            "tenant_id": "tenant-local",
                            "auth_mode": "jwt",
                            "heartbeat_interval_sec": store.heartbeat_interval_sec,
                            "access_token": token,
                        },
                    )
                    return

                agent_id = store._auth_agent(headers)
                if not agent_id:
                    self._send_json(401, {"error": "unauthorized"})
                    return

                if path == "/v1/agents/heartbeat":
                    store.state["agents"][agent_id]["last_heartbeat"] = datetime.now(timezone.utc).isoformat()
                    store._persist_locked()
                    self._send_json(
                        200,
                        {
                            "server_time": datetime.now(timezone.utc).isoformat(),
                            "heartbeat_interval_sec": store.heartbeat_interval_sec,
                            "diag_commands": [],
                            "approved_actions": [],
                        },
                    )
                    return

                if path == "/v1/agents/lease":
                    queue = store.state["leases_queue"]
                    if not queue:
                        self._send_json(204, None)
                        return
                    lease = queue.pop(0)
                    lease_id = str(lease.get("lease_id") or lease.get("id") or "")
                    if lease_id:
                        store.state["active_leases"][lease_id] = {"agent_id": agent_id, "lease": lease}
                    store._persist_locked()
                    self._send_json(200, {"lease": lease})
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 5 and parts[:3] == ["v1", "agents", "leases"]:
                    lease_id, action = parts[3], parts[4]
                    if action == "renew":
                        store._persist_locked()
                        self._send_json(200, {"expires_at": datetime.now(timezone.utc).isoformat()})
                        return
                    if action == "release":
                        store.state["active_leases"].pop(lease_id, None)
                        store._persist_locked()
                        self._send_json(204, None)
                        return
                    if action == "result":
                        idem = str(headers.get("idempotency-key") or body.get("idempotency_key") or "")
                        if idem and idem in store.state["idempotency"]:
                            prior = store.state["idempotency"][idem]
                            self._send_json(200, {"recorded_status": prior["status"], "duplicate": True})
                            return
                        status = body.get("status")
                        if idem:
                            store.state["idempotency"][idem] = {"lease_id": lease_id, "status": status, "body": body}
                        store.state["active_leases"].pop(lease_id, None)
                        store._persist_locked()
                        self._send_json(200, {"recorded_status": status, "duplicate": False})
                        return

                self._send_json(404, {"error": "not_found"})

    return _ControlPlaneHandler


def start_control_plane(store: ControlPlaneStore, host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    store.load_or_init()
    server = ThreadingHTTPServer((host, port), make_handler(store))
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{actual_port}"

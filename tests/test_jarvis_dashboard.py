"""Offline unit tests for Stage 4 Lightweight Local Web Dashboard HTTP API."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from jarvis import approvals, project_status, web_dashboard
from jarvis.brain import TEMPLATE_ENV_CONTENT
from jarvis.config import load_config, setup_logger
from jarvis.memory import MemoryStore
from jarvis.rag import RagIndex


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips_root",
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


def _http_json(url: str, *, method: str = "GET", body: dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req_headers = {"User-Agent": "JarvisTest/1.0"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return exc.code, payload


class WebDashboardApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_dash_test_"))
        self.cfg = _temp_cfg(self.tmp)
        self._orig_xdg = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = str(self.tmp / "xdg")

    def tearDown(self) -> None:
        if self._orig_xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = self._orig_xdg
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_token_generation_permissions_and_env_template(self) -> None:
        self.assertIn("JARVIS_DASHBOARD_TOKEN=", TEMPLATE_ENV_CONTENT)
        self.assertFalse(self.cfg["dashboard"]["enabled"])
        self.assertEqual(self.cfg["dashboard"]["host"], "127.0.0.1")

        log_path = self.tmp / "logs" / "dash_tok.log"
        logger = setup_logger("test.dash.token", log_path)
        env_path = self.cfg["_resolved_paths"]["env_file"]
        token = web_dashboard.ensure_dashboard_token(self.cfg, logger=logger)
        self.assertTrue(token.startswith("jdb_"))
        self.assertTrue(env_path.is_file())
        if os.name != "nt":
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)
        # Re-calling returns the same persisted token idempotently
        self.assertEqual(web_dashboard.ensure_dashboard_token(self.cfg, logger=logger), token)
        # Secret token must never appear in logs
        self.assertNotIn(token, log_path.read_text(encoding="utf-8"))

    def test_api_auth_status_memory_tasks_approvals_and_stop_toggle(self) -> None:
        MemoryStore(self.cfg).remember(
            title="Whop Campaign Guide",
            content="Submit clean 1080x1920 vertical clips without watermarks.",
            tags=["whop", "clips"],
            category="Concepts",
        )
        RagIndex(self.cfg).index(embed=False)

        pending_post = approvals.request_approval(
            "post_public",
            "dashboard_test",
            "Stage highlight clip",
            {"platform": "tiktok", "caption": "Clip ready"},
            cfg=self.cfg,
        )
        pending_spend = approvals.request_approval(
            "spend_money",
            "dashboard_test",
            "Spend $50",
            {"amount": 50},
            cfg=self.cfg,
        )

        token = "jdb_test_secret_dashboard_token_9876"
        log_path = self.tmp / "logs" / "dash_api.log"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.api", log_path),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        try:
            auth_h = {"Authorization": f"Bearer {token}"}

            # 1) Unauthenticated POST mutations must be rejected with 401
            for route, payload in (
                ("/api/tasks", {"text": "Should be blocked"}),
                ("/api/approve", {"id": pending_post.stem}),
                ("/api/reject", {"id": pending_spend.stem}),
                ("/api/stop", {}),
                ("/api/resume", {}),
            ):
                code, res = _http_json(base + route, method="POST", body=payload)
                self.assertEqual(code, 401, (route, res))
                self.assertFalse(res["ok"])

            # Bad token also fails 401
            code_bad, _ = _http_json(
                base + "/api/tasks",
                method="POST",
                body={"text": "bad"},
                headers={"Authorization": "Bearer wrong_token"},
            )
            self.assertEqual(code_bad, 401)

            # 2) GET /api/status surfaces live runtime + provider health + RAG stats cleanly
            code_st, st = _http_json(base + "/api/status")
            self.assertEqual(code_st, 200)
            self.assertTrue(st["ok"])
            self.assertIn("ram", st)
            self.assertIn("provider_health", st)
            self.assertGreater(st["rag"]["chunks_total"], 0)
            self.assertFalse(st["kill_switch_stopped"])

            # 3) GET /api/memory?q=... retrieves relevant RAG chunks
            code_mem, mem = _http_json(base + "/api/memory?q=Whop+Campaign")
            self.assertEqual(code_mem, 200)
            self.assertTrue(mem["ok"])
            self.assertTrue(any(h.get("slug") == "whop-campaign-guide" for h in mem["hits"]))

            # 4) Authenticated POST /api/tasks enqueues cleanly (and appears in GET /api/tasks)
            code_add, added = _http_json(
                base + "/api/tasks",
                method="POST",
                body={"text": "Inspect clip batch status"},
                headers=auth_h,
            )
            self.assertEqual(code_add, 201)
            self.assertTrue(added["ok"])
            code_tasks, tasks_payload = _http_json(base + "/api/tasks")
            self.assertEqual(code_tasks, 200)
            self.assertEqual(len(tasks_payload["queued"]), 1)
            self.assertEqual(len(tasks_payload["waiting_approvals"]), 2)

            # 5) POST /api/approve executes known post_public cleanly and keeps spend_money fail-closed
            code_app1, app1 = _http_json(
                base + "/api/approve",
                method="POST",
                body={"id": pending_post.stem},
                headers={"X-Jarvis-Token": token},
            )
            self.assertEqual(code_app1, 200)
            self.assertTrue(app1["executed"])

            code_app2, app2 = _http_json(
                base + "/api/approve",
                method="POST",
                body={"id": pending_spend.stem},
                headers=auth_h,
            )
            self.assertEqual(code_app2, 200)
            self.assertFalse(app2["executed"])
            self.assertEqual(app2["status"], "no_executor")
            self.assertIn("no executor", app2["message"].lower())

            # 6) POST /api/stop creates ~/jarvis/STOP, blocks approvals, and /api/resume clears it
            code_stop, stop_res = _http_json(base + "/api/stop", method="POST", body={}, headers=auth_h)
            self.assertEqual(code_stop, 200)
            self.assertTrue(stop_res["stopped"])
            self.assertTrue((self.tmp / "STOP").is_file())

            pending_blocked = approvals.request_approval("post_public", "test", "Blocked by STOP", {}, cfg=self.cfg)
            code_blk, blk = _http_json(
                base + "/api/approve",
                method="POST",
                body={"id": pending_blocked.stem},
                headers=auth_h,
            )
            self.assertEqual(code_blk, 409)
            self.assertEqual(blk["status"], "stopped")

            code_res, res_res = _http_json(base + "/api/resume", method="POST", body={}, headers=auth_h)
            self.assertEqual(code_res, 200)
            self.assertFalse(res_res["stopped"])
            self.assertFalse((self.tmp / "STOP").exists())

            code_rej, rej = _http_json(
                base + "/api/reject",
                method="POST",
                body={"id": pending_blocked.stem},
                headers=auth_h,
            )
            self.assertEqual(code_rej, 200)
            self.assertEqual(rej["status"], "rejected")
        finally:
            server.shutdown()
            server.server_close()

        log_txt = log_path.read_text(encoding="utf-8")
        self.assertNotIn(token, log_txt)

    def test_non_loopback_bind_requires_token_on_get_endpoints(self) -> None:
        token = "jdb_nonloop_secret_token_4444"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="0.0.0.0",
            port=0,
            token=token,
            logger=setup_logger("test.dash.nonloop", self.tmp / "logs" / "dash_nonloop.log"),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            code_unauth, _ = _http_json(base + "/api/status")
            self.assertEqual(code_unauth, 401)
            code_auth, st = _http_json(base + "/api/status", headers={"Authorization": f"Bearer {token}"})
            self.assertEqual(code_auth, 200)
            self.assertTrue(st["ok"])
        finally:
            server.shutdown()
            server.server_close()

    def test_pwa_routes_index_manifest_sw_and_icon(self) -> None:
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="0.0.0.0",
            port=0,
            token="jdb_pwa_token_1234",
            logger=setup_logger("test.dash.pwa", self.tmp / "logs" / "dash_pwa.log"),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for route, expect_ct, markers in (
                ("/", "text/html", ["Jarvis Control", "/manifest.webmanifest", "/sw.js", "/api/approve", "/api/stop", "/api/memory"]),
                ("/sw.js", "application/javascript", ["/api/", "caches.match", "caches.open"]),
                ("/icon.svg", "image/svg+xml", ["<svg", "viewBox"]),
            ):
                with urllib.request.urlopen(base + route, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(expect_ct, resp.headers.get("Content-Type", ""))
                    body = resp.read().decode("utf-8")
                for marker in markers:
                    self.assertIn(marker, body, (route, marker))

            with urllib.request.urlopen(base + "/manifest.webmanifest", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("application/manifest+json", resp.headers.get("Content-Type", ""))
                manifest = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(manifest["name"], "Jarvis")
            self.assertEqual(manifest["display"], "standalone")
            self.assertTrue(manifest["theme_color"])
            self.assertTrue(any(ic.get("src") == "/icon.svg" for ic in manifest["icons"]))
        finally:
            server.shutdown()
            server.server_close()

    @unittest.skipIf(os.name == "nt", "POSIX bash wrapper test for jarvis-dashboard")
    def test_jarvis_dashboard_cli_lifecycle_and_status_visibility(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        dash_sh = repo_root / "jarvis-dashboard"
        self.assertTrue(dash_sh.is_file())
        syn = subprocess.run(["bash", "-n", str(dash_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("127.0.0.1", 0))
            free_port = probe_sock.getsockname()[1]

        isolated = copy.deepcopy(self.cfg)
        isolated.pop("_resolved_paths", None)
        isolated.pop("_config_path", None)
        isolated["paths"]["env_file"] = str(self.tmp / "config" / ".env")
        isolated["dashboard"]["host"] = "127.0.0.1"
        isolated["dashboard"]["port"] = free_port
        cfg_file = self.tmp / "config.json"
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        self.cfg["dashboard"]["host"] = "127.0.0.1"
        self.cfg["dashboard"]["port"] = free_port

        env = {
            "JARVIS_HOME_DIR": str(self.tmp),
            "JARVIS_CONFIG": str(cfg_file),
            "PYTHONPATH": str(repo_root),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }

        try:
            # 1) Start dashboard CLI cleanly
            p_start = subprocess.run([str(dash_sh), "start"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_start.returncode, 0, p_start.stdout + p_start.stderr)
            self.assertIn("Started Dashboard:", p_start.stdout)
            self.assertTrue((self.tmp / "config" / ".env").is_file())
            self.assertTrue((self.tmp / "data" / "dashboard.pid").is_file())

            # Token must NEVER be printed to stdout or logged
            env_txt = (self.tmp / "config" / ".env").read_text(encoding="utf-8")
            tok_line = next(ln for ln in env_txt.splitlines() if ln.startswith("JARVIS_DASHBOARD_TOKEN="))
            tok_val = tok_line.split("=", 1)[1].strip()
            self.assertNotIn(tok_val, p_start.stdout)

            # 2) Idempotent second start
            p_again = subprocess.run([str(dash_sh), "start"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_again.returncode, 0)
            self.assertIn("already running", p_again.stdout)

            # 2b) Already running without JARVIS_DASHBOARD_TOKEN warns and exits 1
            env_path = self.tmp / "config" / ".env"
            env_path.write_text("", encoding="utf-8")
            try:
                p_no_tok = subprocess.run([str(dash_sh), "start"], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(p_no_tok.returncode, 1)
                self.assertIn("JARVIS_DASHBOARD_TOKEN is not configured", p_no_tok.stderr)
                self.assertIn("./jarvis-dashboard stop && ./jarvis-dashboard start", p_no_tok.stderr)
            finally:
                env_path.write_text(env_txt, encoding="utf-8")

            # 3) ./jarvis-dashboard status + ./jarvis-status surface running URL cleanly
            p_stat = subprocess.run([str(dash_sh), "status"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_stat.returncode, 0)
            self.assertIn(f"http://127.0.0.1:{free_port}/", p_stat.stdout)

            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("status must not hit network")):
                st = project_status.collect_project_status(
                    self.cfg,
                    skip_tests=True,
                    test_count_override=0,
                    meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                )
            self.assertTrue(st["dashboard"]["running"])
            st_txt = project_status.format_project_status(st)
            self.assertIn(f"Dashboard: running (PID {st['dashboard']['pid']}) at http://127.0.0.1:{free_port}/", st_txt)

            # 4) Verify live GET / responds over loopback
            with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("Jarvis Control", resp.read().decode("utf-8"))
        finally:
            p_stop = subprocess.run([str(dash_sh), "stop"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_stop.returncode, 0, p_stop.stdout + p_stop.stderr)
            self.assertFalse((self.tmp / "data" / "dashboard.pid").exists())
            p_after = subprocess.run([str(dash_sh), "status"], env=env, capture_output=True, text=True, check=False)
            self.assertIn("stopped", p_after.stdout.lower())


    def test_voice_ask_endpoint_handles_valid_empty_and_kill_switch(self) -> None:
        token = "jdb_voice_test_token_9876"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.voice", self.tmp / "logs" / "dash_voice.log"),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        try:
            # 1) Empty message -> 400
            req_empty = urllib.request.Request(
                base + "/api/voice/ask",
                data=json.dumps({"text": "   "}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_empty:
                urllib.request.urlopen(req_empty, timeout=5)
            self.assertEqual(ctx_empty.exception.code, 400)

            # 2) Valid query with voice override -> 200
            fake_res = {
                "ok": True,
                "query": "hello",
                "reply": "Systems nominal.",
                "source": "mock",
                "memory_used": True,
                "tts": {"ok": False, "engine": "skipped", "wav_path": None},
                "playback": {"played": False},
            }
            with mock.patch("jarvis.web_dashboard.answer_query", return_value=fake_res) as m_ask:
                req_ok = urllib.request.Request(
                    base + "/api/voice/ask",
                    data=json.dumps({"text": "hello", "language": "en", "voice": "bm_george", "speak": False}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req_ok, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["reply"], "Systems nominal.")
                called_cfg = m_ask.call_args.kwargs["cfg"]
                self.assertEqual(called_cfg["voice"]["kokoro_voice"], "bm_george")

            # 3) Kill switch active -> 409
            with mock.patch(
                "jarvis.web_dashboard.answer_query",
                side_effect=web_dashboard.KillSwitchActiveError("STOP file present"),
            ):
                req_stop = urllib.request.Request(
                    base + "/api/voice/ask",
                    data=json.dumps({"text": "hello", "speak": False}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_stop:
                    urllib.request.urlopen(req_stop, timeout=5)
                self.assertEqual(ctx_stop.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_companion_route_and_diagnostic_scan_ui(self) -> None:
        token = "jdb_diag_companion_tok_4321"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/", timeout=5) as resp_root:
                self.assertEqual(resp_root.status, 200)
                root_html = resp_root.read().decode("utf-8")
                self.assertIn("Run Diagnostic Scan", root_html)
                self.assertIn('id="scanBtn"', root_html)
                self.assertIn("/api/diagnostics", root_html)

            with urllib.request.urlopen(base + "/companion", timeout=5) as resp_comp:
                self.assertEqual(resp_comp.status, 200)
                self.assertIn("text/html", resp_comp.headers.get("Content-Type", ""))
                comp_html = resp_comp.read().decode("utf-8")
                self.assertIn("Jarvis", comp_html)

            with urllib.request.urlopen(base + "/api/diagnostics?clean=1", timeout=5) as resp_diag:
                self.assertEqual(resp_diag.status, 200)
                diag = json.loads(resp_diag.read().decode("utf-8"))
                self.assertTrue(diag.get("ok"))
                self.assertIn("os", diag)
                self.assertIn("cpu", diag)
                self.assertIn("memory", diag)
                self.assertTrue(diag.get("clean_dry_run", {}).get("dry_run"))
        finally:
            server.shutdown()
            server.server_close()


    def test_send_json_handles_broken_pipe(self) -> None:
        from jarvis.web_dashboard import DashboardRequestHandler
        h = DashboardRequestHandler.__new__(DashboardRequestHandler)
        h.send_response = h.send_header = lambda *a: None
        h.end_headers = lambda: None
        h.headers = {}
        class _Dead: write = lambda self, b: (_ for _ in ()).throw(BrokenPipeError(32, "Broken pipe"))
        h.wfile = _Dead(); h._send_json(200, {"ok": True})
        self.assertTrue(h.close_connection)


    def test_brain_local_ollama_chat_and_fallback(self) -> None:
        from unittest.mock import patch
        from jarvis.brain import GroqBrain
        class _R:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b"{\"message\":{\"content\":\"<think>x</think>Hello local\"}}"
        cfg = {"brain": {"provider_order": ["local"], "ollama_model": "qwen3.5:4b"}}
        with patch("urllib.request.urlopen", return_value=_R()):
            r = GroqBrain(cfg).chat([{"role": "user", "content": "hi"}])
        self.assertTrue(r.ok and r.provider == "ollama" and r.content == "Hello local")
        with patch("urllib.request.urlopen", side_effect=OSError("refused")):
            r2 = GroqBrain(cfg).chat([{"role": "user", "content": "hi"}])
        self.assertFalse(r2.ok) and self.assertTrue(r2.offline)


if __name__ == "__main__":
    unittest.main()


class CompanionStateApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.cfg = load_config()
        self.cfg["paths"]["data_dir"] = str(self.tmp / "data")
        self.cfg["paths"]["logs_dir"] = str(self.tmp / "logs")
        self._orig_xdg = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = str(self.tmp / "xdg")

    def tearDown(self) -> None:
        if self._orig_xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = self._orig_xdg
        self._td.cleanup()

    def test_companion_state_decide_auth_validation_and_transitions(self) -> None:
        state_file = self.tmp / "xdg" / "jarvis" / "companion_state.json"
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                {
                    "offline_first": True,
                    "require_login": False,
                    "providers": [],
                    "approvals": [
                        {"id": "comp_app_1", "action": "post_public", "detail": "Clip 1", "status": "pending"},
                        {"id": "comp_app_2", "action": "send_message", "detail": "DM 2", "status": "pending"},
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        token = "jdb_test_companion_token_4321"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.companion", self.tmp / "logs" / "comp.log"),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        auth_h = {"Authorization": f"Bearer {token}"}

        try:
            # 1) Unauthenticated POST is rejected with 401
            code_unauth, res_unauth = _http_json(
                base + "/api/companion_state/decide",
                method="POST",
                body={"id": "comp_app_1", "decision": "approved"},
            )
            self.assertEqual(code_unauth, 401)
            self.assertFalse(res_unauth["ok"])

            # 2) Invalid decision -> 400; missing ID -> 404
            code_bad, _ = _http_json(
                base + "/api/companion_state/decide",
                method="POST",
                body={"id": "comp_app_1", "decision": "maybe"},
                headers=auth_h,
            )
            self.assertEqual(code_bad, 400)

            code_miss, _ = _http_json(
                base + "/api/companion_state/decide",
                method="POST",
                body={"id": "does_not_exist", "decision": "approved"},
                headers=auth_h,
            )
            self.assertEqual(code_miss, 404)

            # 3) Authenticated approve and reject persist cleanly
            code_ok, res_ok = _http_json(
                base + "/api/companion_state/decide",
                method="POST",
                body={"id": "comp_app_1", "decision": "approved"},
                headers=auth_h,
            )
            self.assertEqual(code_ok, 200)
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["approval"]["status"], "approved")

            code_rej, res_rej = _http_json(
                base + "/api/companion_state/decide",
                method="POST",
                body={"id": "comp_app_2", "decision": "rejected"},
                headers=auth_h,
            )
            self.assertEqual(code_rej, 200)
            self.assertTrue(res_rej["ok"])
            self.assertEqual(res_rej["approval"]["status"], "rejected")

            # 4) GET /api/companion_state reflects both updated statuses
            code_get, res_get = _http_json(base + "/api/companion_state")
            self.assertEqual(code_get, 200)
            by_id = {item["id"]: item["status"] for item in res_get["companion_state"]["approvals"]}
            self.assertEqual(by_id["comp_app_1"], "approved")
            self.assertEqual(by_id["comp_app_2"], "rejected")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_companion_state_offline_first_toggle(self) -> None:
        token = "jdb_test_offline_token_7890"
        server = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.offline", self.tmp / "logs" / "off.log"),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        auth_h = {"Authorization": f"Bearer {token}"}
        try:
            code_u, _ = _http_json(base + "/api/companion_state/offline_first", method="POST", body={"enabled": False})
            self.assertEqual(code_u, 401)
            code_bad, _ = _http_json(base + "/api/companion_state/offline_first", method="POST", body={"enabled": "yes"}, headers=auth_h)
            self.assertEqual(code_bad, 400)
            code_off, res_off = _http_json(base + "/api/companion_state/offline_first", method="POST", body={"enabled": False}, headers=auth_h)
            self.assertEqual(code_off, 200)
            self.assertFalse(res_off["offline_first"])
            code_on, res_on = _http_json(base + "/api/companion_state/offline_first", method="POST", body={"enabled": True}, headers=auth_h)
            self.assertEqual(code_on, 200)
            self.assertTrue(res_on["offline_first"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_voice_ask_task_hint_creates_sm_bridge(self) -> None:
        import tempfile
        from unittest import mock
        from jarvis import queue as task_queue
        from jarvis.brain import BrainResult
        from jarvis.config import load_config, get_path
        from jarvis.statemachine import TaskStateMachine

        goal = "run generate digest"
        tok = "jdb_test_voice_bridge_tok"
        with tempfile.TemporaryDirectory(prefix="jarvis_vb_") as td:
            tmp = Path(td)
            cfg = load_config()
            cfg["_resolved_paths"] = dict(cfg.get("_resolved_paths") or {})
            cfg["_resolved_paths"].update({
                "data_dir": tmp / "data",
                "approvals_pending_dir": tmp / "p",
                "approvals_approved_dir": tmp / "a",
                "task_queue_file": tmp / "queue.json",
                "tasks_file": tmp / "tasks.json",
                "audit_file": tmp / "audit.jsonl",
            })
            (tmp / "data").mkdir(parents=True, exist_ok=True)
            (tmp / "p").mkdir(parents=True, exist_ok=True)
            (tmp / "a").mkdir(parents=True, exist_ok=True)
            server = web_dashboard.create_dashboard_server(
                cfg, host="127.0.0.1", port=0, token=tok,
                logger=setup_logger("test.dash.vb", tmp / "vb.log"),
            )
            thread = threading.Thread(target=server.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with mock.patch("jarvis.voice.GroqBrain") as FakeBrain:
                    FakeBrain.return_value.chat.return_value = BrainResult(
                        ok=False, offline=True, content="", model=None,
                    )
                    code, body = _http_json(
                        base + "/api/voice/ask",
                        method="POST",
                        body={"text": goal, "speak": False},
                        headers={"Authorization": f"Bearer {tok}"},
                    )
                self.assertEqual(code, 200)
                self.assertTrue(body.get("ok"))
                reply = body.get("reply") or ""
                self.assertIn("Queued as task task_", reply)

                q_tasks = task_queue.list(cfg=cfg)
                matches = [t for t in q_tasks if "generate digest" in str(t.get("goal", "")).lower()]
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0].get("status"), "bridged")
                self.assertTrue(str(matches[0].get("bridged_sm_id", "")).startswith("task_"))

                sm = TaskStateMachine(get_path(cfg, "data_dir") / "tasks.db")
                sm_row = sm.get_task(matches[0]["bridged_sm_id"])
                self.assertIsNotNone(sm_row)
                self.assertEqual(sm_row["state"], "queued")
                journal = sm.recent_journal(sm_row["id"], limit=5)
                self.assertTrue(any(
                    j["from_state"] == "new" and j["to_state"] == "queued"
                    for j in journal
                ))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_post_tasks_mirrors_into_statemachine(self) -> None:
        import json as _json, tempfile, urllib.request as _ur
        from jarvis.config import load_config, get_path
        from jarvis.statemachine import TaskStateMachine

        goal = "اختبار مزامنة المهام العربية"
        tok = "jdb_test_mirror_token_1234"
        with tempfile.TemporaryDirectory(prefix="jarvis_mirror_") as td:
            tmp = Path(td)
            cfg = load_config()
            cfg["_resolved_paths"] = dict(cfg.get("_resolved_paths") or {})
            cfg["_resolved_paths"].update({
                "data_dir": tmp / "data",
                "approvals_pending_dir": tmp / "p",
                "approvals_approved_dir": tmp / "a",
                "task_queue_file": tmp / "queue.json",
                "tasks_file": tmp / "tasks.json",
                "audit_file": tmp / "audit.jsonl",
            })
            (tmp / "data").mkdir(parents=True, exist_ok=True)
            (tmp / "p").mkdir(parents=True, exist_ok=True)
            (tmp / "a").mkdir(parents=True, exist_ok=True)
            server = web_dashboard.create_dashboard_server(
                cfg, host="127.0.0.1", port=0, token=tok,
                logger=setup_logger("test.dash.mirror", tmp / "mirror.log"),
            )
            thread = threading.Thread(target=server.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                code, body = _http_json(
                    base + "/api/tasks", method="POST",
                    body={"text": goal},
                    headers={"Authorization": f"Bearer {tok}"},
                )
                self.assertEqual(code, 201)
                self.assertTrue(body.get("ok"))
                q_id = body["task"]["id"]

                sm = TaskStateMachine(get_path(cfg, "data_dir") / "tasks.db")
                row = sm.next_resumable_or_queued()
                self.assertIsNotNone(row)
                self.assertEqual(row["goal"], goal)
                self.assertEqual(row["state"], "queued")

                journal = sm.recent_journal(row["id"], limit=10)
                self.assertTrue(any(
                    j["from_state"] == "new" and j["to_state"] == "queued"
                    and f"dashboard_enqueue:{q_id}" in j["reason"]
                    for j in journal
                ))

                # Bridge fix: queue entry must be marked bridged and skipped by next().
                from jarvis import queue as task_queue
                q_tasks = task_queue.list(cfg=cfg)
                matches = [t for t in q_tasks if t.get("id") == q_id]
                self.assertEqual(len(matches), 1, "queue entry for POSTed task not found")
                self.assertEqual(matches[0].get("status"), "bridged")
                self.assertEqual(matches[0].get("bridged_sm_id"), row["id"])
                self.assertIsNone(
                    task_queue.next(max_attempts=3, cfg=cfg),
                    "bridged queue entry must not be claimable by next()",
                )

                # Write-back: SM terminal transition flips queue.json entry to completed.
                sm.transition(row["id"], "planning", "test pickup")
                sm.transition(row["id"], "acting", "test act")
                sm.transition(
                    row["id"], "done", "test done",
                    result_patch={"step_1": {"ok": True, "tool": "test"}},
                )
                q_after = [t for t in task_queue.list(cfg=cfg) if t.get("id") == q_id]
                self.assertEqual(len(q_after), 1)
                self.assertEqual(q_after[0].get("status"), "completed")
                self.assertEqual(q_after[0].get("sm_state"), "done")
                self.assertIsInstance(q_after[0].get("result"), dict)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


    def test_companion_ui_includes_tasks_panel(self):
        from pathlib import Path
        ui_html = (Path(__file__).resolve().parent.parent / "desktop" / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("jarvis-tasks-panel", ui_html)
        self.assertIn("refreshJarvisTasks", ui_html)
        self.assertIn("/api/tasks", ui_html)

    def test_tasks_panel_markup_and_controls(self):
        from pathlib import Path
        import re
        ui_html = (Path(__file__).resolve().parent.parent / "desktop" / "ui" / "index.html").read_text(encoding="utf-8")
        m = re.search(r'<section id="jarvis-tasks-panel"[^>]*>.*?</section>', ui_html, flags=re.S)
        self.assertIsNotNone(m, "#jarvis-tasks-panel section missing")
        panel = m.group(0)
        self.assertIn('aria-live="polite"', panel)
        self.assertIn("button", panel)

class ApprovalRejectWriteBackTests(unittest.TestCase):
    def test_reject_request_flips_waiting_approval_queue_entry(self) -> None:
        import json as _json
        import tempfile
        from jarvis import approvals, queue
        from jarvis.config import load_config

        with tempfile.TemporaryDirectory(prefix="jarvis_rej_") as td:
            tmp = Path(td)
            cfg = load_config()
            cfg["_resolved_paths"] = dict(cfg.get("_resolved_paths") or {})
            cfg["_resolved_paths"].update({
                "data_dir": tmp / "data",
                "approvals_pending_dir": tmp / "p",
                "approvals_approved_dir": tmp / "a",
                "task_queue_file": tmp / "queue.json",
                "tasks_file": tmp / "tasks.json",
                "audit_file": tmp / "audit.jsonl",
            })
            (tmp / "data").mkdir(parents=True, exist_ok=True)
            (tmp / "p").mkdir(parents=True, exist_ok=True)
            (tmp / "a").mkdir(parents=True, exist_ok=True)

            task = queue.add("goal needing approval", cfg=cfg)
            tid = task["id"]
            queue.fail(tid, {"reason": "needs approval"}, status="waiting_approval", cfg=cfg)
            before = [x for x in queue.list(cfg=cfg) if x.get("id") == tid]
            self.assertEqual(len(before), 1)
            self.assertEqual(before[0].get("status"), "waiting_approval")

            approval_id = "20261220T000000Z_test_123456"
            (tmp / "p" / f"{approval_id}.json").write_text(_json.dumps({
                "id": approval_id,
                "status": "pending",
                "action_type": "shell",
                "payload": {"task_id": tid, "wanted_to_do": "ls"},
            }))

            res = approvals.reject_request(approval_id, cfg=cfg, actor="test")
            self.assertTrue(res.get("ok"))

            after = [x for x in queue.list(cfg=cfg) if x.get("id") == tid]
            self.assertEqual(len(after), 1)
            self.assertEqual(after[0].get("status"), "failed")


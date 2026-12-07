"""Offline unit tests for Stage/Phase II Step 2 hardware-adaptive LLM router."""
from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from jarvis import model_router, project_status, web_dashboard
from jarvis.config import load_config, setup_logger


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips_root",
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "clips_done": base_dir / "done",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


class ModelRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_router_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_low_ram_avoids_local_and_routes_to_healthy_cloud(self) -> None:
        res = model_router.select_model(
            task_type="code",
            prefer_local=True,
            available_ram_mb=1200,
            ollama_models=["qwen2.5-coder:3b", "llama3.2:3b"],
            breaker_state={
                "gemini": {"cooling_down": False, "cap_reached": False},
                "groq": {"cooling_down": False, "cap_reached": False},
            },
            config=self.cfg,
        )
        self.assertEqual(res["provider"], "gemini")
        self.assertEqual(res["tier"], "cloud_primary")
        self.assertTrue(res["model"])
        self.assertFalse(res["constraints"]["local_eligible"])
        self.assertEqual(res["available_ram_mb"], 1200)
        self.assertIn("1200", res["reason"])

    def test_ollama_offline_degrades_gracefully_to_cloud_then_offline_fallback(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
            res_cloud = model_router.select_model(
                task_type="chat",
                prefer_local=True,
                available_ram_mb=3200,
                breaker_state={
                    "gemini": {"cooling_down": False, "cap_reached": False},
                    "groq": {"cooling_down": False, "cap_reached": False},
                },
                config=self.cfg,
            )
        self.assertEqual(res_cloud["provider"], "gemini")
        self.assertEqual(res_cloud["tier"], "cloud_primary")
        self.assertFalse(res_cloud["constraints"]["ollama_reachable"])

        # Gemini cooling down -> skips to groq cloud_secondary
        res_groq = model_router.select_model(
            task_type="chat",
            prefer_local=False,
            available_ram_mb=3200,
            breaker_state={
                "gemini": {"cooling_down": True, "cooldown_remaining_s": 180, "cap_reached": False},
                "groq": {"cooling_down": False, "cap_reached": False},
            },
            config=self.cfg,
        )
        self.assertEqual(res_groq["provider"], "groq")
        self.assertEqual(res_groq["tier"], "cloud_secondary")
        self.assertIn("gemini", res_groq["constraints"]["skipped_providers"])

        # Both Gemini cooling down and Groq at daily cap -> offline_fallback with model=None
        res_off = model_router.select_model(
            task_type="summarize",
            prefer_local=False,
            available_ram_mb=3200,
            breaker_state={
                "gemini": {"cooling_down": True, "cooldown_remaining_s": 120, "cap_reached": False},
                "groq": {"cooling_down": False, "cap_reached": True},
            },
            config=self.cfg,
        )
        self.assertEqual(res_off["provider"], "offline_fallback")
        self.assertIsNone(res_off["model"])
        self.assertEqual(res_off["tier"], "offline_fallback")
        self.assertIn("gemini", res_off["constraints"]["skipped_providers"])
        self.assertIn("groq", res_off["constraints"]["skipped_providers"])

    def test_local_task_matching_ram_tiers_and_secret_redaction(self) -> None:
        models = ["nomic-embed-text:latest", "llama3.2:3b", "qwen2.5-coder:3b"]

        r_code = model_router.select_model(
            task_type="code",
            prefer_local=True,
            available_ram_mb=2400,
            ollama_models=models,
            config=self.cfg,
        )
        self.assertEqual(r_code["provider"], "ollama")
        self.assertEqual(r_code["model"], "qwen2.5-coder:3b")
        self.assertEqual(r_code["tier"], "local_small")

        r_chat = model_router.select_model(
            task_type="chat",
            prefer_local=True,
            available_ram_mb=5000,
            ollama_models=models,
            config=self.cfg,
        )
        self.assertEqual(r_chat["provider"], "ollama")
        self.assertEqual(r_chat["model"], "llama3.2:3b")
        self.assertEqual(r_chat["tier"], "local_medium")

        r_embed = model_router.select_model(
            task_type="embed",
            prefer_local=True,
            available_ram_mb=2400,
            ollama_models=models,
            config=self.cfg,
        )
        self.assertEqual(r_embed["provider"], "ollama")
        self.assertEqual(r_embed["model"], "nomic-embed-text:latest")

        # HTTP /api/tags probe path works offline via mocked response and never exposes secrets
        fake_tags = json.dumps({"models": [{"name": "llama3.2:3b"}]}).encode("utf-8")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return fake_tags

        self.cfg["brain"]["primary_model"] = "model_gsk_secret_token_should_redact_999"
        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            r_probe = model_router.select_model(
                task_type="chat",
                prefer_local=True,
                available_ram_mb=2600,
                config=self.cfg,
            )
        self.assertEqual(r_probe["provider"], "ollama")
        self.assertEqual(r_probe["model"], "llama3.2:3b")

        r_redacted = model_router.select_model(
            task_type="chat",
            prefer_local=False,
            available_ram_mb=2600,
            breaker_state={"gemini": {"cooling_down": True}, "groq": {"cooling_down": False}},
            config=self.cfg,
        )
        self.assertNotIn("gsk_secret_token_should_redact_999", json.dumps(r_redacted))

    def test_jarvis_route_cli_dashboard_api_and_status_visibility(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        raw_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
        isolated = copy.deepcopy(raw_cfg)
        isolated["paths"] = {
            "jarvis_home": str(self.tmp),
            "clips_root": str(self.tmp / "clips_root"),
            "clips_inbox": str(self.tmp / "inbox"),
            "clips_drafts": str(self.tmp / "drafts"),
            "clips_done": str(self.tmp / "done"),
            "logs_dir": "logs",
            "data_dir": "data",
            "approvals_pending_dir": "approvals/pending",
            "approvals_approved_dir": "approvals/approved",
            "memory_dir": "data/memory",
            "stop_file": "STOP",
            "env_file": str(self.tmp / "config" / ".env"),
        }
        cfg_file = self.tmp / "config.json"
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        env = dict(os.environ)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(repo_root)

        # 1) `jarvis route --task code --ram-mb 1200 --no-probe --json` via jarvis.cli
        p_cli = subprocess.run(
            [sys.executable, "-m", "jarvis.cli", "route", "--task", "code", "--ram-mb", "1200", "--no-probe", "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(p_cli.returncode, 0, p_cli.stderr)
        cli_out = json.loads(p_cli.stdout)
        self.assertEqual(cli_out["task_type"], "code")
        self.assertEqual(cli_out["provider"], "gemini")
        self.assertEqual(cli_out["tier"], "cloud_primary")

        # 2) `./jarvis-status` surfaces Router: line with zero network calls or model spawns
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")):
            st = project_status.collect_project_status(
                self.cfg,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 3200},
            )
            txt = project_status.format_project_status(st)
        self.assertIn("router", st)
        self.assertIn("Router:", txt)
        self.assertIn("avail_ram=3200MB", txt)

        # 3) GET /api/router respects loopback success and non-loopback token auth
        def _fetch(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict]:
            req = urllib.request.Request(url, method="GET", headers=headers or {})
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8", errors="replace"))

        token = "jdb_router_api_secret_1234"
        srv_local = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.router.local", self.tmp / "logs" / "dash_router_local.log"),
        )
        th_local = threading.Thread(target=srv_local.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th_local.start()
        try:
            code, data = _fetch(f"http://127.0.0.1:{srv_local.server_port}/api/router?task=code&probe=0")
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(data["task_type"], "code")
            self.assertIn("provider", data)
            self.assertIn("tier", data)
        finally:
            srv_local.shutdown()
            srv_local.server_close()

        srv_remote = web_dashboard.create_dashboard_server(
            self.cfg,
            host="0.0.0.0",
            port=0,
            token=token,
            logger=setup_logger("test.dash.router.remote", self.tmp / "logs" / "dash_router_remote.log"),
        )
        th_remote = threading.Thread(target=srv_remote.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th_remote.start()
        try:
            base_r = f"http://127.0.0.1:{srv_remote.server_port}"
            code_u, _ = _fetch(base_r + "/api/router?task=chat&probe=0")
            self.assertEqual(code_u, 401)
            code_a, ok_r = _fetch(
                base_r + "/api/router?task=chat&probe=0",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(code_a, 200)
            self.assertTrue(ok_r["ok"])
        finally:
            srv_remote.shutdown()
            srv_remote.server_close()


if __name__ == "__main__":
    unittest.main()

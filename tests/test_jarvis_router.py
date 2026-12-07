"""Offline unit tests for Stage/Phase II Step 2 hardware-adaptive LLM router."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis import model_router
from jarvis.config import load_config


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


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for per-provider circuit breaker, daily caps, cooldown expiry, and status output."""
from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis import project_status
from jarvis.brain import GroqBrain, get_provider_health_summary
from jarvis.config import load_config, setup_logger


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
    cfg["brain"]["backoff_base_seconds"] = 0.001
    cfg["brain"]["max_retries"] = 1
    cfg["brain"]["circuit_breaker"] = {
        "failure_threshold": 2,
        "cooldown_seconds": 120,
        "daily_caps": {"gemini": 3, "groq": 5},
    }
    return cfg


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


def _win_safe_env(home_dir: Path, **extra: str) -> dict[str, str]:
    env = {
        "HOME": str(home_dir),
        "USERPROFILE": str(home_dir),
        **extra,
    }
    drive, tail = os.path.splitdrive(str(home_dir))
    if drive:
        env["HOMEDRIVE"] = drive
        env["HOMEPATH"] = tail or "\\"
    for win_key in ("SYSTEMROOT", "COMSPEC", "TEMP", "TMP"):
        if win_key in os.environ:
            env[win_key] = os.environ[win_key]
    return env


class ProviderCircuitBreakerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_breaker_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_429_triggers_cooldown_skips_cooling_provider_and_restores_on_expiry(self) -> None:
        now = [1_700_000_000.0]
        seen_hosts: list[str] = []
        gemini_fails = True

        def fake_urlopen(req, timeout=30):
            seen_hosts.append(req.full_url)
            if "generativelanguage.googleapis.com" in req.full_url:
                if gemini_fails:
                    raise urllib.error.HTTPError(req.full_url, 429, "Rate limit", {}, io.BytesIO(b"429"))
                return _FakeResp({"candidates": [{"content": {"parts": [{"text": "gemini back"}]}}]})
            return _FakeResp({"choices": [{"message": {"content": "groq ok"}}]})

        self.cfg.setdefault("brain", {})["provider_order"] = ["gemini", "groq", "local"]
        brain = GroqBrain(
            self.cfg,
            logger=setup_logger("test.breaker.cd", self.tmp / "logs" / "b1.log"),
            clock_fn=lambda: now[0],
        )
        env = _win_safe_env(self.tmp, GEMINI_API_KEY="AIza_fake_cb", GROQ_API_KEY="gsk_fake_cb")
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                # 2 consecutive 429 failures trip Gemini cooldown (both fall back to Groq)
                r1 = brain.chat([{"role": "user", "content": "one"}])
                r2 = brain.chat([{"role": "user", "content": "two"}])
                self.assertEqual((r1.provider, r2.provider), ("groq", "groq"))
                self.assertEqual(sum(1 for u in seen_hosts if "googleapis.com" in u), 2)

                # While cooling down, Gemini is skipped completely without hitting urlopen
                seen_hosts.clear()
                r3 = brain.chat([{"role": "user", "content": "three"}])
                self.assertTrue(r3.ok)
                self.assertEqual(r3.provider, "groq")
                self.assertFalse(any("googleapis.com" in u for u in seen_hosts))

                # ./jarvis-status surfaces daily call counts and active Gemini cooldown
                health_summary = get_provider_health_summary(self.cfg, now_epoch=now[0])
                self.assertTrue(health_summary["gemini"]["cooling_down"])
                self.assertEqual(health_summary["gemini"]["calls_today"], 2)
                self.assertEqual(health_summary["groq"]["calls_today"], 3)

                with mock.patch("jarvis.brain.time.time", return_value=now[0]):
                    st = project_status.collect_project_status(
                        self.cfg,
                        skip_tests=True,
                        test_count_override=0,
                        meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                    )
                status_txt = project_status.format_project_status(st)
                self.assertIn("Providers:", status_txt)
                self.assertIn("gemini=2/3 (cooldown", status_txt)
                self.assertIn("groq=3/5 (ok)", status_txt)

                # Advance clock past cooldown_seconds (120s) -> Gemini is restored
                now[0] += 125.0
                gemini_fails = False
                seen_hosts.clear()
                r4 = brain.chat([{"role": "user", "content": "four"}])
                self.assertTrue(r4.ok)
                self.assertEqual(r4.provider, "gemini")
                self.assertEqual(r4.content, "gemini back")
                self.assertTrue(any("googleapis.com" in u for u in seen_hosts))
                restored = get_provider_health_summary(self.cfg, now_epoch=now[0])
                self.assertFalse(restored["gemini"]["cooling_down"])
                self.assertEqual(restored["gemini"]["consecutive_failures"], 0)

    def test_daily_cap_degrades_immediately_to_next_provider(self) -> None:
        now = [1_700_010_000.0]
        seen_providers: list[str] = []

        def fake_urlopen(req, timeout=30):
            if "generativelanguage.googleapis.com" in req.full_url:
                seen_providers.append("gemini")
                return _FakeResp({"candidates": [{"content": {"parts": [{"text": "gem"}]}}]})
            seen_providers.append("groq")
            return _FakeResp({"choices": [{"message": {"content": "grq"}}]})

        self.cfg.setdefault("brain", {})["provider_order"] = ["gemini", "groq", "local"]
        brain = GroqBrain(
            self.cfg,
            logger=setup_logger("test.breaker.cap", self.tmp / "logs" / "b2.log"),
            clock_fn=lambda: now[0],
        )
        env = _win_safe_env(self.tmp, GEMINI_API_KEY="AIza_fake_cap", GROQ_API_KEY="gsk_fake_cap")
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                # Daily cap for gemini is 3; 4th call must skip gemini and hit groq directly
                for _ in range(3):
                    res = brain.chat([{"role": "user", "content": "ok"}])
                    self.assertEqual(res.provider, "gemini")
                res4 = brain.chat([{"role": "user", "content": "over cap"}])
                self.assertTrue(res4.ok)
                self.assertEqual(res4.provider, "groq")
                self.assertEqual(seen_providers, ["gemini", "gemini", "gemini", "groq"])

        summary = get_provider_health_summary(self.cfg, now_epoch=now[0])
        self.assertTrue(summary["gemini"]["cap_reached"])
        self.assertEqual(summary["gemini"]["calls_today"], 3)
        self.assertEqual(summary["groq"]["calls_today"], 1)

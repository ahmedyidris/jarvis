"""Automated verification suite covering all Jarvis phases (Phases 1-7)."""

from __future__ import annotations

import copy
import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis.approvals import list_requests, request_approval, require_or_queue
from jarvis.brain import (
    GroqBrain,
    PROVIDER_ORDER,
    TEMPLATE_ENV_CONTENT,
    ensure_env_template,
    extract_json_payload,
    get_brain_status,
    load_gemini_api_key,
    load_groq_api_key,
)
from jarvis.providers.gemini import (
    GEMINI_MODEL,
    GeminiMissingKeyError,
    GeminiProvider,
    select_flash_model,
)
from jarvis.clipper import choose_highlight_window, clamp_highlight_window, publish_clip
from jarvis.config import load_config, setup_logger
from jarvis.digest import generate_daily_digest
from jarvis.paper_trader import assert_paper_only_limits, evaluate_sma_signal, run_paper_trader
from jarvis.scheduler import is_job_due
from jarvis.watch_clips import scan_inbox_once


def _make_temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "env_file": base_dir / "config" / ".env",
    }
    cfg["watcher"]["stability_wait_seconds"] = 0.1
    cfg["watcher"]["stability_checks"] = 2
    return cfg


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class JarvisTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_test_"))
        self.cfg = _make_temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_phase2_env_template_permissions_and_key_loading(self) -> None:
        env_path = self.cfg["_resolved_paths"]["env_file"]
        created = ensure_env_template(env_path)
        self.assertTrue(created)
        self.assertEqual(env_path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(load_groq_api_key(self.cfg, create_template=False))

        env_path.write_text('GROQ_API_KEY="gsk_test_from_file"\n', encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_groq_api_key(self.cfg, create_template=False), "gsk_test_from_file")

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_from_env"}, clear=False):
            self.assertEqual(load_groq_api_key(self.cfg, create_template=False), "gsk_from_env")

    def test_phase2_brain_retry_fallback_and_offline(self) -> None:
        logger = setup_logger("test.brain", self.tmp / "logs" / "brain.log")
        self.cfg["brain"]["backoff_base_seconds"] = 0.01
        self.cfg["brain"]["max_retries"] = 2
        brain = GroqBrain(self.cfg, logger=logger)

        with mock.patch.dict(os.environ, {}, clear=True):
            res = brain.chat([{"role": "user", "content": "hi"}])
            self.assertFalse(res.ok)
            self.assertTrue(res.offline)

        calls = []

        def fake_urlopen(req, timeout=30):
            body = json.loads(req.data.decode("utf-8"))
            calls.append(body["model"])
            if body["model"] == "openai/gpt-oss-120b":
                raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, io.BytesIO(b"busy"))
            return _FakeResponse({"choices": [{"message": {"content": '```json\n{"start": 5, "end": 22}\n```'}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_fake_unit"}, clear=False):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                res = brain.ask_json("sys", "usr")
        self.assertTrue(res.ok)
        self.assertFalse(res.offline)
        self.assertEqual(res.model, "llama-3.3-70b-versatile")
        self.assertEqual(res.parsed_json, {"start": 5, "end": 22})
        self.assertEqual(calls.count("openai/gpt-oss-120b"), 2)
        self.assertEqual(calls.count("llama-3.3-70b-versatile"), 1)
        self.assertEqual(extract_json_payload("prefix {\"a\": 1} suffix"), {"a": 1})

    def test_phase2_gemini_env_template_and_model_discovery(self) -> None:
        self.assertEqual(PROVIDER_ORDER, ("gemini", "groq", "local"))
        self.assertEqual(GEMINI_MODEL, "gemini-2.5-flash")
        self.assertIn("GEMINI_API_KEY=", TEMPLATE_ENV_CONTENT)
        self.assertIn("no credit card", TEMPLATE_ENV_CONTENT.lower())

        env_path = self.cfg["_resolved_paths"]["env_file"]
        ensure_env_template(env_path)
        self.assertEqual(env_path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(load_gemini_api_key(self.cfg, create_template=False))
            provider = GeminiProvider(self.cfg, logger=setup_logger("test.gemini.missing", self.tmp / "logs" / "g1.log"))
            with self.assertRaises(GeminiMissingKeyError):
                provider.chat([{"role": "user", "content": "hi"}])

        env_path.write_text('GEMINI_API_KEY="AIza_from_env_file"\n', encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_gemini_api_key(self.cfg, create_template=False), "AIza_from_env_file")

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_from_os_env"}, clear=True):
            self.assertEqual(load_gemini_api_key(self.cfg, create_template=False), "AIza_from_os_env")

        self.assertEqual(
            select_flash_model(
                [
                    {"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                ]
            ),
            "gemini-2.5-flash",
        )

        urls_seen: list[str] = []

        def fake_models_then_generate(req, timeout=30):
            urls_seen.append(req.full_url)
            self.assertEqual(req.get_header("X-goog-api-key"), "AIza_unit_key")
            if req.full_url.endswith("/models"):
                return _FakeResponse(
                    {
                        "models": [
                            {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    }
                )
            if "models/stale-model:generateContent" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"missing"))
            return _FakeResponse({"candidates": [{"content": {"parts": [{"text": "confirmed ok"}]}}]})

        cfg_refresh = copy.deepcopy(self.cfg)
        cfg_refresh["brain"]["gemini_model"] = "stale-model"
        provider_refresh = GeminiProvider(
            cfg_refresh,
            logger=setup_logger("test.gemini.refresh", self.tmp / "logs" / "g2.log"),
        )
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_unit_key"}, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_models_then_generate):
                text, active_model, attempts = provider_refresh.chat([{"role": "user", "content": "ping"}])
        self.assertEqual(text, "confirmed ok")
        self.assertEqual(active_model, "gemini-2.5-flash")
        self.assertEqual(attempts, 2)
        self.assertTrue(any(u.endswith("/models") for u in urls_seen))

        provider_default = GeminiProvider(
            self.cfg,
            logger=setup_logger("test.gemini.confirm", self.tmp / "logs" / "g3.log"),
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_models_then_generate):
            confirmed = provider_default.confirm_model("AIza_unit_key")
        self.assertEqual(confirmed, GEMINI_MODEL)

    def test_phase2_provider_order_gemini_first_and_fallthrough(self) -> None:
        logger = setup_logger("test.brain.order", self.tmp / "logs" / "brain_order.log")
        self.cfg["brain"]["backoff_base_seconds"] = 0.01
        self.cfg["brain"]["max_retries"] = 1
        brain = GroqBrain(self.cfg, logger=logger)

        # 1. Gemini selected first when GEMINI_API_KEY is present (even when GROQ_API_KEY is also set).
        seen_hosts: list[str] = []

        def fake_gemini_ok(req, timeout=30):
            seen_hosts.append(req.full_url)
            self.assertEqual(req.get_header("X-goog-api-key"), "AIza_first")
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
            return _FakeResponse({"candidates": [{"content": {"parts": [{"text": '{"provider_test": 1}'}]}}]})

        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "AIza_first", "GROQ_API_KEY": "gsk_second"},
            clear=True,
        ):
            status = get_brain_status(self.cfg)
            self.assertEqual(status["provider_order"], ["gemini", "groq", "local"])
            self.assertTrue(status["gemini_configured"])
            self.assertEqual(status["mode"], "online-ready")
            with mock.patch("urllib.request.urlopen", side_effect=fake_gemini_ok):
                res = brain.ask_json("sys", "usr")
        self.assertTrue(res.ok)
        self.assertFalse(res.offline)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.model, "gemini-2.5-flash")
        self.assertEqual(res.parsed_json, {"provider_test": 1})
        self.assertEqual(len(seen_hosts), 1)
        self.assertIn("generativelanguage.googleapis.com", seen_hosts[0])

        # 2. Missing GEMINI_API_KEY falls through cleanly to Groq without raising.
        seen_hosts.clear()

        def fake_groq_only(req, timeout=30):
            seen_hosts.append(req.full_url)
            return _FakeResponse({"choices": [{"message": {"content": "groq direct"}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_only"}, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_groq_only):
                res_no_gem = brain.chat([{"role": "user", "content": "hi"}])
        self.assertTrue(res_no_gem.ok)
        self.assertEqual(res_no_gem.provider, "groq")
        self.assertEqual(res_no_gem.content, "groq direct")
        self.assertEqual(len(seen_hosts), 1)
        self.assertIn("api.groq.com", seen_hosts[0])

        # 3. Simulated 429 and 503 from Gemini fall through cleanly to Groq.
        for code, err_label in ((429, "Too Many Requests"), (503, "Service Unavailable")):
            order_trace: list[str] = []

            def fake_gemini_fail_then_groq(req, timeout=30, status_code=code, label=err_label):
                if "generativelanguage.googleapis.com" in req.full_url:
                    order_trace.append("gemini")
                    raise urllib.error.HTTPError(req.full_url, status_code, label, {}, io.BytesIO(b"rate_or_server"))
                order_trace.append("groq")
                return _FakeResponse({"choices": [{"message": {"content": f"groq fallback {status_code}"}}]})

            with mock.patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "AIza_busy", "GROQ_API_KEY": "gsk_fallback"},
                clear=True,
            ):
                with mock.patch("urllib.request.urlopen", side_effect=fake_gemini_fail_then_groq):
                    res_fallthrough = brain.chat([{"role": "user", "content": "hi"}])
            self.assertTrue(res_fallthrough.ok)
            self.assertFalse(res_fallthrough.offline)
            self.assertEqual(res_fallthrough.provider, "groq")
            self.assertEqual(res_fallthrough.content, f"groq fallback {code}")
            self.assertEqual(order_trace, ["gemini", "groq"])

        # 4. Both keys absent -> local/offline fallback without crashing.
        with mock.patch.dict(os.environ, {}, clear=True):
            res_local = brain.chat([{"role": "user", "content": "hi"}])
        self.assertFalse(res_local.ok)
        self.assertTrue(res_local.offline)
        self.assertEqual(res_local.provider, "local")

    def test_phase3_window_clamping_and_transcript_selection(self) -> None:
        self.assertEqual(clamp_highlight_window(10, 28, 40.0), (10.0, 28.0, "brain_selected"))
        self.assertEqual(clamp_highlight_window(-3, 50, 40.0), (0.0, 30.0, "brain_selected"))
        self.assertEqual(clamp_highlight_window(35, 38, 40.0), (25.0, 40.0, "brain_selected"))
        self.assertEqual(clamp_highlight_window(20, 10, 40.0), (0.0, 25.0, "fallback_invalid_range"))

        logger = setup_logger("test.clipper", self.tmp / "logs" / "clipper.log")
        mock_brain = mock.MagicMock()
        mock_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            offline=False,
            model="openai/gpt-oss-120b",
            parsed_json={"start": 12.5, "end": 32.0, "reason": "Best explanation"},
        )
        segs = [{"start": 12.5, "end": 32.0, "text": "Here is the key insight."}]
        choice = choose_highlight_window(segs, 40.0, self.cfg, logger, brain=mock_brain)
        self.assertEqual(choice["start"], 12.5)
        self.assertEqual(choice["end"], 32.0)
        self.assertEqual(choice["source"], "brain_selected")
        sent_user_prompt = mock_brain.ask_json.call_args.args[1]
        self.assertIn("Here is the key insight.", sent_user_prompt)
        self.assertNotIn("/home/", sent_user_prompt)

    def test_phase4_watcher_ignores_non_mp4_survives_bad_file_and_dedups(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        inbox.mkdir(parents=True, exist_ok=True)
        drafts.mkdir(parents=True, exist_ok=True)

        (inbox / "notes.txt").write_text("ignore me", encoding="utf-8")
        (inbox / "broken.mp4").write_bytes(b"not a real mp4 file")

        valid_mp4 = inbox / "good_clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=15",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                str(valid_mp4),
            ],
            check=True,
        )

        logger = setup_logger("test.watcher", self.tmp / "logs" / "watcher.log")
        with mock.patch("jarvis.clipper.transcribe_video", return_value=([], None)):
            first = scan_inbox_once(self.cfg, logger)
            second = scan_inbox_once(self.cfg, logger)

        self.assertEqual(first["processed"], 1)
        self.assertEqual(first["failed"], 1)
        self.assertEqual(first["ignored"], 1)
        self.assertTrue((drafts / "good_clip-highlight.mp4").is_file())
        self.assertEqual(second["processed"], 0)
        self.assertEqual(second["skipped"], 2)

    def test_phase5_scheduler_and_digest(self) -> None:
        job_daily = {"name": "digest", "time_of_day": "23:55", "enabled": True}
        self.assertFalse(is_job_due(job_daily, None, datetime(2026, 12, 3, 12, 0)))
        self.assertTrue(is_job_due(job_daily, None, datetime(2026, 12, 3, 23, 56)))
        self.assertFalse(
            is_job_due(job_daily, {"last_run_local_date": "2026-12-03"}, datetime(2026, 12, 3, 23, 59))
        )

        job_interval = {"name": "ping", "interval_minutes": 10, "enabled": True}
        self.assertTrue(is_job_due(job_interval, None, datetime(2026, 12, 3, 10, 0)))

        digest_path = generate_daily_digest(self.cfg, target_date=datetime(2026, 12, 3, 23, 56))
        content = digest_path.read_text(encoding="utf-8")
        self.assertIn("JARVIS DAILY DIGEST - 2026-12-03", content)
        self.assertIn("PAPER TRADING SUMMARY", content)

    def test_phase6_approval_gate_never_auto_approves(self) -> None:
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        drafts.mkdir(parents=True, exist_ok=True)
        clip = drafts / "sample-highlight.mp4"
        clip.write_bytes(b"mp4bytes")

        req_path = request_approval(
            "send_message",
            "test",
            "Send hello",
            payload={"api_key": "should_not_leak", "recipient": "friend"},
            cfg=self.cfg,
        )
        req_json = json.loads(req_path.read_text(encoding="utf-8"))
        self.assertEqual(req_json["payload"]["api_key"], "[REDACTED]")

        res1 = publish_clip(clip, platform="youtube_shorts", caption="Test", cfg=self.cfg)
        self.assertEqual(res1["status"], "pending_approval")
        pending_file = Path(res1["pending_file"])
        self.assertTrue(pending_file.is_file())
        self.assertEqual(len(list_requests(self.cfg["_resolved_paths"]["approvals_approved_dir"])), 0)

        # Simulate manual move by the user
        approved_target = self.cfg["_resolved_paths"]["approvals_approved_dir"] / pending_file.name
        shutil.move(str(pending_file), str(approved_target))
        res2 = publish_clip(clip, platform="youtube_shorts", caption="Test", cfg=self.cfg)
        self.assertEqual(res2["status"], "approved_no_connector")

        # Second call cannot reuse already-executed approval
        res3 = require_or_queue(
            "post_public",
            "jarvis.clipper",
            "Post again",
            payload={"clip_path": str(clip)},
            match_key="clip_path",
            cfg=self.cfg,
        )
        self.assertFalse(res3.approved)

    def test_phase7_paper_trader_limits_buy_and_sell(self) -> None:
        bad_cfg = copy.deepcopy(self.cfg)
        bad_cfg["paper_trader"]["allow_real_orders"] = True
        with self.assertRaises(RuntimeError):
            assert_paper_only_limits(bad_cfg)

        uptrend = [100.0] * 18 + [105.0, 110.0, 115.0, 120.0, 125.0]
        self.assertEqual(evaluate_sma_signal(uptrend, short_window=5, long_window=20)["signal"], "BUY")

        buy_result = run_paper_trader(self.cfg, price_fetcher=lambda _s, _c, _l: uptrend)
        self.assertTrue(buy_result["paper_only"])
        self.assertEqual(buy_result["trades_executed"], 3)
        self.assertLess(buy_result["cash"], 10000.0)

        downtrend = [130.0] * 18 + [110.0, 105.0, 100.0, 95.0, 90.0]
        sell_result = run_paper_trader(self.cfg, price_fetcher=lambda _s, _c, _l: downtrend)
        self.assertEqual(sell_result["trades_executed"], 3)
        self.assertEqual(sell_result["positions"], {})

        csv_path = self.cfg["_resolved_paths"]["data_dir"] / "paper_trades.csv"
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["side"], "PAPER_BUY")
        self.assertEqual(rows[-1]["side"], "PAPER_SELL")


if __name__ == "__main__":
    unittest.main()

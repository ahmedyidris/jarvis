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

from jarvis import asr_groq, clipper as clipper_mod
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
    _extract_candidate_text,
    get_model_cache_path,
    load_cached_gemini_model,
    select_flash_model,
)
from jarvis.clipper import (
    CAPTION_MIN_LANGUAGE_PROB,
    MIN_CLIP_LANGUAGE_PROBABILITY,
    check_ram_headroom,
    choose_highlight_window,
    clamp_highlight_window,
    process_clip,
    publish_clip,
    transcribe_video,
)
from jarvis.safety import LowMemoryError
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
        if os.name != "nt":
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
            with mock.patch("urllib.request.urlopen",
                            side_effect=urllib.error.URLError("offline")):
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
        self.assertEqual(res.model, brain.fallback_model)
        self.assertEqual(res.parsed_json, {"start": 5, "end": 22})
        self.assertEqual(calls.count("openai/gpt-oss-120b"), 2)
        self.assertEqual(calls.count(brain.fallback_model), 1)
        self.assertEqual(extract_json_payload("prefix {\"a\": 1} suffix"), {"a": 1})

    def test_phase2_gemini_env_template_and_model_discovery(self) -> None:
        self.assertEqual(PROVIDER_ORDER, ("groq", "gemini", "openrouter", "local"))
        self.assertEqual(GEMINI_MODEL, "gemini-3.5-flash")
        self.assertIn("GEMINI_API_KEY=", TEMPLATE_ENV_CONTENT)
        self.assertIn("no credit card", TEMPLATE_ENV_CONTENT.lower())

        env_path = self.cfg["_resolved_paths"]["env_file"]
        ensure_env_template(env_path)
        if os.name != "nt":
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

        # Filtering & version preference: generateContent + flash only, drop -image/-tts/-preview, pick highest version
        filtered_choice = select_flash_model(
            [
                {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4.0-flash-image", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4.0-flash-tts", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4.0-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.10-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-99-flash", "supportedGenerationMethods": ["embedContent"]},
            ]
        )
        self.assertEqual(filtered_choice, "gemini-3.10-flash-lite")

        urls_seen: list[str] = []

        def fake_self_heal(req, timeout=30):
            urls_seen.append(req.full_url)
            self.assertEqual(req.get_header("X-goog-api-key"), "AIza_unit_key")
            if req.full_url.endswith("/models"):
                return _FakeResponse(
                    {
                        "models": [
                            {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3.6-flash-image", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3.6-flash-tts", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3.6-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    }
                )
            if "models/gemini-3.5-flash:generateContent" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"deprecated"))
            return _FakeResponse({"candidates": [{"content": {"parts": [{"text": "healed ok"}]}}]})

        cfg_heal = copy.deepcopy(self.cfg)
        cfg_heal["brain"]["max_retries"] = 1
        logger_heal = setup_logger("test.gemini.heal", self.tmp / "logs" / "g_heal.log")
        provider_heal = GeminiProvider(cfg_heal, logger=logger_heal)
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_unit_key"}, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_self_heal):
                with self.assertLogs("test.gemini.heal", level="WARNING") as log_ctx:
                    text, active_model, attempts = provider_heal.chat([{"role": "user", "content": "ping"}])
        self.assertEqual(text, "healed ok")
        self.assertEqual(active_model, "gemini-3.5-flash-lite")
        self.assertEqual(attempts, 2)
        self.assertTrue(any(u.endswith("/models") for u in urls_seen))
        self.assertTrue(any("gemini-3.5-flash-lite" in line and "404" in line for line in log_ctx.output))

        cache_path = get_model_cache_path(cfg_heal)
        self.assertTrue(cache_path.is_file())
        cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        self.assertEqual(cached_payload["model"], "gemini-3.5-flash-lite")
        self.assertEqual(cached_payload["replaced_model"], "gemini-3.5-flash")
        self.assertEqual(load_cached_gemini_model(cfg_heal), "gemini-3.5-flash-lite")

        # Next GeminiProvider reads model_cache.json immediately without repeating the 404
        urls_seen.clear()
        provider_cached = GeminiProvider(
            cfg_heal,
            logger=setup_logger("test.gemini.cached", self.tmp / "logs" / "g_cached.log"),
        )
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_unit_key"}, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_self_heal):
                text2, model2, attempts2 = provider_cached.chat([{"role": "user", "content": "ping2"}])
        self.assertEqual(text2, "healed ok")
        self.assertEqual(model2, "gemini-3.5-flash-lite")
        self.assertEqual(attempts2, 1)
        self.assertEqual(len(urls_seen), 1)
        self.assertIn("models/gemini-3.5-flash-lite:generateContent", urls_seen[0])

    def test_phase2_provider_order_gemini_first_and_fallthrough(self) -> None:
        logger = setup_logger("test.brain.order", self.tmp / "logs" / "brain_order.log")
        self.cfg["brain"]["backoff_base_seconds"] = 0.01
        self.cfg["brain"]["max_retries"] = 1
        self.cfg["brain"]["provider_order"] = ["gemini", "groq", "openrouter", "local"]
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
            self.assertEqual(status["provider_order"], ["gemini", "groq", "openrouter", "local"])
            self.assertTrue(status["gemini_configured"])
            self.assertEqual(status["mode"], "online-ready")
            with mock.patch("urllib.request.urlopen", side_effect=fake_gemini_ok):
                res = brain.ask_json("sys", "usr")
        self.assertTrue(res.ok)
        self.assertFalse(res.offline)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.model, "gemini-3.5-flash")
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

        # 4. Simulated 404 from Gemini self-heals once, and if that retry also fails, falls through to Groq.
        cfg_404_fall = copy.deepcopy(self.cfg)
        cfg_404_fall["brain"]["backoff_base_seconds"] = 0.01
        cfg_404_fall["brain"]["max_retries"] = 2
        brain_404_fall = GroqBrain(
            cfg_404_fall,
            logger=setup_logger("test.brain.404fall", self.tmp / "logs" / "brain_404fall.log"),
        )
        trace_404: list[str] = []

        def fake_404_retry_fails_then_groq(req, timeout=30):
            trace_404.append(req.full_url)
            if req.full_url.endswith("/models"):
                return _FakeResponse(
                    {"models": [{"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]}]}
                )
            if "generativelanguage.googleapis.com" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"missing"))
            return _FakeResponse({"choices": [{"message": {"content": "groq after 404 retry failed"}}]})

        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "AIza_404", "GROQ_API_KEY": "gsk_fallback"},
            clear=True,
        ):
            with mock.patch("urllib.request.urlopen", side_effect=fake_404_retry_fails_then_groq):
                res_404_fall = brain_404_fall.chat([{"role": "user", "content": "hi"}])
        self.assertTrue(res_404_fall.ok)
        self.assertEqual(res_404_fall.provider, "groq")
        self.assertEqual(res_404_fall.content, "groq after 404 retry failed")
        self.assertEqual(
            trace_404,
            [
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
                "https://generativelanguage.googleapis.com/v1beta/models",
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
                "https://api.groq.com/openai/v1/chat/completions",
            ],
        )

        # 5. Both keys absent -> local/offline fallback without crashing.
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("urllib.request.urlopen",
                            side_effect=urllib.error.URLError("offline")):
                res_local = brain.chat([{"role": "user", "content": "hi"}])
        self.assertFalse(res_local.ok)
        self.assertTrue(res_local.offline)
        self.assertEqual(res_local.provider, "local")

    def test_phase2_gemini_thought_parts_and_brain_latency_logging(self) -> None:
        # 1) Thought-only parts are skipped and remaining text parts are concatenated.
        parsed = _extract_candidate_text(
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"thought": "internal reasoning"},
                                {"thoughtSignature": "sig_abc"},
                                {"thought": True, "thoughtSignature": "sig_def"},
                                {"thought": True, "text": "hidden chain of thought"},
                                {"text": "Online "},
                                {"text": "and ready.", "thoughtSignature": "sig_final"},
                            ]
                        },
                    }
                ]
            }
        )
        self.assertEqual(parsed, "Online and ready.")

        # 2) All-thought response raises ValueError containing finishReason and parts count.
        with self.assertRaises(ValueError) as err_ctx:
            _extract_candidate_text(
                {
                    "candidates": [
                        {
                            "finishReason": "MAX_TOKENS",
                            "content": {
                                "parts": [
                                    {"thought": True, "thoughtSignature": "sig1"},
                                    {"thoughtSignature": "sig2"},
                                ]
                            },
                        }
                    ]
                }
            )
        err_msg = str(err_ctx.exception)
        self.assertIn("MAX_TOKENS", err_msg)
        self.assertIn("parts=2", err_msg)

        # 3) Brain logs per-call latency at INFO with provider, model, latency_ms, and approximate token counts.
        logger = setup_logger("test.brain.telemetry", self.tmp / "logs" / "brain_telemetry.log")
        self.cfg["brain"]["max_retries"] = 1
        brain = GroqBrain(self.cfg, logger=logger)

        def fake_gemini_resp(req, timeout=30):
            return _FakeResponse(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"thoughtSignature": "sig_only"},
                                    {"text": "Telemetry works"},
                                ]
                            },
                        }
                    ]
                }
            )

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_tel"}, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_gemini_resp):
                with self.assertLogs("test.brain.telemetry", level="INFO") as tel_logs:
                    res = brain.chat([{"role": "user", "content": "Say hello cleanly"}])
        self.assertTrue(res.ok)
        self.assertIsNotNone(res.latency_ms)
        self.assertTrue(
            any(
                "provider=gemini" in line
                and "model=gemini-3.5-flash" in line
                and "latency_ms=" in line
                and "approx_tokens_in=" in line
                and "approx_tokens_out=" in line
                for line in tel_logs.output
            ),
            tel_logs.output,
        )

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

    def test_phase3_clipper_hardened_transcribe_loud_fallback_and_3072_cap(self) -> None:
        logger = setup_logger("test.clipper.hardened", self.tmp / "logs" / "clipper_h.log")
        fake_vid = self.tmp / "clip.mp4"
        fake_vid.write_bytes(b"mp4")

        primary_model = str(self.cfg["clips"].get("whisper_model", "base"))
        fallback_model = str(self.cfg["clips"].get("whisper_fallback_model", "tiny"))
        raw_tv = getattr(transcribe_video, "__wrapped__", transcribe_video)
        wrapped_tv = asr_groq.wrap(raw_tv)

        # 0) Groq-first succeeds without touching local faster_whisper
        groq_segs = [{"start": 0.5, "end": 2.5, "text": "Groq first works.", "words": [{"word": "Groq", "start": 0.5, "end": 1.0}]}]
        meta_groq: dict = {}
        with mock.patch("jarvis.asr_groq.transcribe_groq", return_value=(groq_segs, "whisper-large-v3")):
            with mock.patch.dict("sys.modules", {"faster_whisper": None}):
                segs_g, used_g = wrapped_tv(fake_vid, self.cfg, logger, has_audio=True, meta_out=meta_groq)
        self.assertEqual(used_g, "whisper-large-v3")
        self.assertEqual(segs_g, groq_segs)
        self.assertEqual(meta_groq.get("gate"), "passed")
        self.assertEqual(meta_groq.get("word_count"), 1)

        # 1) When Groq fails, fallback to local passes hardened flags + word_timestamps=True and logs language/probability
        fake_seg = mock.MagicMock(start=1.0, end=3.5, text="Hello world")
        fake_info = mock.MagicMock(language="en", language_probability=0.98)
        fake_model_ok = mock.MagicMock()
        fake_model_ok.transcribe.return_value = ([fake_seg], fake_info)
        fake_whisper_cls = mock.MagicMock(return_value=fake_model_ok)

        with mock.patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq down")):
            with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=fake_whisper_cls)}):
                with self.assertLogs("test.clipper.hardened", level="INFO") as logs_ok:
                    segs, used_model = wrapped_tv(fake_vid, self.cfg, logger, has_audio=True)

        self.assertEqual(used_model, primary_model)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["text"], "Hello world")
        call_kwargs = fake_model_ok.transcribe.call_args.kwargs
        self.assertEqual(call_kwargs["beam_size"], 5)
        self.assertTrue(call_kwargs["vad_filter"])
        self.assertEqual(call_kwargs["vad_parameters"], {"min_silence_duration_ms": 500})
        self.assertFalse(call_kwargs["condition_on_previous_text"])
        self.assertTrue(call_kwargs["word_timestamps"])
        self.assertEqual(call_kwargs["temperature"], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(call_kwargs["no_speech_threshold"], 0.6)
        self.assertEqual(call_kwargs["log_prob_threshold"], -1.0)
        self.assertEqual(call_kwargs["compression_ratio_threshold"], 2.4)
        self.assertTrue(any("Groq failed" in ln and "using local" in ln for ln in logs_ok.output), logs_ok.output)
        self.assertTrue(
            any("info.language=en" in ln and "info.language_probability=0.98" in ln for ln in logs_ok.output),
            logs_ok.output,
        )

        # 2) Local fallback from primary model to fallback_model ('tiny') logs loudly at ERROR
        def fake_whisper_fallback(size, **_kwargs):
            if size == primary_model:
                raise RuntimeError("mkl_malloc: failed to allocate memory")
            return fake_model_ok

        with mock.patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq down")):
            with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=fake_whisper_fallback)}):
                with self.assertLogs("test.clipper.hardened", level="ERROR") as err_logs:
                    segs_fb, used_fb = wrapped_tv(fake_vid, self.cfg, logger, has_audio=True)
        self.assertEqual(used_fb, fallback_model)
        self.assertEqual(len(segs_fb), 1)
        self.assertTrue(
            any("FALLBACK" in ln and primary_model in ln and fallback_model in ln for ln in err_logs.output),
            err_logs.output,
        )

        # 3) process_clip uses MemAvailable >= 800 MB headroom check (no RLIMIT_DATA cap)
        self.assertFalse(hasattr(clipper_mod, "CLIP_PROCESS_MEMORY_CAP_MB"))
        self.assertFalse(hasattr(clipper_mod, "apply_process_memory_cap"))
        with self.assertRaises(LowMemoryError):
            check_ram_headroom(self.cfg, meminfo_override={"available_mb": 799})
        with mock.patch("jarvis.clipper.probe_video", side_effect=FileNotFoundError("stop_after_ram")):
            with self.assertRaises(FileNotFoundError):
                process_clip(
                    fake_vid,
                    cfg=self.cfg,
                    logger=logger,
                    ram_override={"total_mb": 14400, "free_mb": 300, "available_mb": 800},
                )

    def test_phase3_clipper_low_language_probability_skips_and_continues_batch(self) -> None:
        self.assertEqual(CAPTION_MIN_LANGUAGE_PROB, 0.75)
        self.assertEqual(MIN_CLIP_LANGUAGE_PROBABILITY, 0.75)
        default_cfg = load_config()
        self.assertEqual(default_cfg["clips"]["CAPTION_MIN_LANGUAGE_PROB"], 0.75)

        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        inbox.mkdir(parents=True, exist_ok=True)
        drafts.mkdir(parents=True, exist_ok=True)

        low_mp4 = inbox / "01_low_conf.mp4"
        high_mp4 = inbox / "02_high_conf.mp4"
        for clip_path in (low_mp4, high_mp4):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=15",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    str(clip_path),
                ],
                check=True,
            )

        class _FakeBatchWhisper:
            def __init__(self, *_args, **_kwargs):
                pass

            def transcribe(self, path_str, **_kwargs):
                name = Path(path_str).name
                if name.startswith("01_low_conf"):
                    return (
                        [mock.MagicMock(start=0.5, end=2.0, text="should not be emitted")],
                        mock.MagicMock(language="ar", language_probability=0.42),
                    )
                return (
                    [mock.MagicMock(start=0.5, end=4.0, text="Clear English caption speech.")],
                    mock.MagicMock(language="en", language_probability=0.95),
                )

        logger = setup_logger("test.clipper.gate", self.tmp / "logs" / "clipper_gate.log")
        raw_tv = getattr(transcribe_video, "__wrapped__", transcribe_video)

        # 1) Direct process_clip falls back when Groq is unavailable; low-probability clip marks low_confidence without draft output
        with mock.patch("jarvis.clipper.transcribe_video", asr_groq.wrap(raw_tv)):
            with mock.patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=_FakeBatchWhisper)}):
                    with self.assertLogs("test.clipper.gate", level="WARNING") as warn_logs:
                        low_res = process_clip(
                            low_mp4,
                            cfg=self.cfg,
                            logger=logger,
                            ram_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                        )
        self.assertEqual(low_res["status"], "low_confidence")
        self.assertEqual(low_res["gate"], "low_confidence")
        self.assertTrue(low_res["skipped"])
        self.assertIsNone(low_res["output"])
        self.assertEqual(low_res["output_paths"], [])
        self.assertEqual(low_res["transcript_segments"], 0)
        self.assertEqual(low_res["segments"], [])
        self.assertFalse((drafts / "01_low_conf-highlight.mp4").exists())
        self.assertTrue(
            any("01_low_conf.mp4" in ln and "ar" in ln and "0.42" in ln for ln in warn_logs.output),
            warn_logs.output,
        )

        # 2) Direct process_clip on high-probability clip passes gate via local fallback and captions normally
        with mock.patch("jarvis.clipper.transcribe_video", asr_groq.wrap(raw_tv)):
            with mock.patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=_FakeBatchWhisper)}):
                    high_res = process_clip(
                        high_mp4,
                        cfg=self.cfg,
                        logger=logger,
                        ram_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                    )
        self.assertEqual(high_res["status"], "ok")
        self.assertEqual(high_res["gate"], "passed")
        self.assertEqual(high_res["transcript_segments"], 1)
        self.assertEqual(high_res["segments"][0]["text"], "Clear English caption speech.")

        # 3) Batch scan_inbox_once marks 01_low_conf low_confidence and processes 02_high_conf via local fallback
        (drafts / "02_high_conf-highlight.mp4").unlink(missing_ok=True)
        with mock.patch("jarvis.clipper.transcribe_video", asr_groq.wrap(raw_tv)):
            with mock.patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=_FakeBatchWhisper)}):
                    with mock.patch("jarvis.watch_clips.check_ram_headroom", return_value={"ok": True, "available_mb": 4000, "threshold_mb": 900}):
                        with mock.patch("jarvis.clipper.check_ram_headroom", return_value={"ok": True, "available_mb": 4000, "threshold_mb": 800}):
                            stats = scan_inbox_once(self.cfg, logger)

        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(stats["processed"], 1)
        self.assertFalse((drafts / "01_low_conf-highlight.mp4").exists())
        self.assertTrue((drafts / "02_high_conf-highlight.mp4").is_file())
        ledger = json.loads((self.cfg["_resolved_paths"]["data_dir"] / "processed_clips.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["01_low_conf.mp4"]["status"], "low_confidence")
        self.assertEqual(ledger["01_low_conf.mp4"]["gate"], "low_confidence")
        self.assertEqual(ledger["02_high_conf.mp4"]["status"], "done")
        self.assertEqual(ledger["02_high_conf.mp4"]["gate"], "passed")

        # 4) Groq-first processes clip without local faster_whisper
        (drafts / "02_high_conf-highlight.mp4").unlink(missing_ok=True)
        groq_segs = [{"start": 0.5, "end": 4.0, "text": "Clear Groq English speech.", "words": [{"word": "Clear", "start": 0.5, "end": 1.0}]}]
        with mock.patch("jarvis.clipper.transcribe_video", asr_groq.wrap(raw_tv)):
            with mock.patch("jarvis.asr_groq.transcribe_groq", return_value=(groq_segs, "whisper-large-v3")):
                with mock.patch.dict("sys.modules", {"faster_whisper": None}):
                    groq_res = process_clip(
                        high_mp4,
                        cfg=self.cfg,
                        logger=logger,
                        ram_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                    )
        self.assertEqual(groq_res["status"], "ok")
        self.assertEqual(groq_res["whisper_model"], "whisper-large-v3")
        self.assertEqual(groq_res["segments"][0]["text"], "Clear Groq English speech.")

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
        with (
            mock.patch("jarvis.clipper.transcribe_video", return_value=([], None)),
            mock.patch(
                "jarvis.watch_clips.check_ram_headroom",
                return_value={"ok": True, "available_mb": 4096, "threshold_mb": 900},
            ),
        ):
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

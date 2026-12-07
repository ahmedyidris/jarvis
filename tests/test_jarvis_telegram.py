"""Offline unit tests for jarvis.telegram_bot (mocked urllib.request.urlopen)."""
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

from jarvis import telegram_bot
from jarvis.approvals import request_approval
from jarvis.brain import TEMPLATE_ENV_CONTENT, ensure_env_template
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
    return cfg


class _FakeHTTPResp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class TelegramBotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_tg_test_"))
        self.cfg = _temp_cfg(self.tmp)
        self.token = "123456789:AAFakeSecretTelegramToken_ABCDEF1234"
        self.allowed_chat = "99887766"
        self.unknown_chat = "11223344"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_env_template_includes_telegram_and_loads_credentials(self) -> None:
        self.assertIn("TELEGRAM_BOT_TOKEN=", TEMPLATE_ENV_CONTENT)
        self.assertIn("TELEGRAM_CHAT_ID=", TEMPLATE_ENV_CONTENT)
        env_path = self.cfg["_resolved_paths"]["env_file"]
        ensure_env_template(env_path)
        env_path.write_text(
            f"TELEGRAM_BOT_TOKEN={self.token}\nTELEGRAM_CHAT_ID={self.allowed_chat}\n",
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            tok, chats = telegram_bot.load_telegram_credentials(self.cfg)
        self.assertEqual(tok, self.token)
        self.assertEqual(chats, frozenset({self.allowed_chat}))

    def test_allowed_chat_runs_status_stop_resume_report_next_and_blocks_shell(self) -> None:
        sent_messages: list[dict] = []
        updates_queue = [
            {"update_id": 10, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "/status"}},
            {"update_id": 11, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "/stop"}},
            {"update_id": 12, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "/next"}},
            {"update_id": 13, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "/report"}},
            {"update_id": 14, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "ls -la /"}},
        ]

        def fake_urlopen(req, timeout=35):
            if req.full_url.endswith("/getUpdates"):
                return _FakeHTTPResp({"ok": True, "result": updates_queue})
            if req.full_url.endswith("/sendMessage"):
                sent_messages.append(json.loads(req.data.decode("utf-8")))
                return _FakeHTTPResp({"ok": True, "result": {"message_id": len(sent_messages)}})
            raise AssertionError(f"Unexpected URL {req.full_url}")

        env = {"TELEGRAM_BOT_TOKEN": self.token, "TELEGRAM_CHAT_ID": self.allowed_chat}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                out = telegram_bot.poll_once(self.cfg, offset=0)

        self.assertEqual(out["next_offset"], 15)
        self.assertEqual(out["handled"], 5)
        self.assertEqual(out["rejected"], 0)
        self.assertTrue((self.tmp / "STOP").is_file())
        self.assertIn("Proof Ladder:", sent_messages[0]["text"])
        self.assertIn("STOP file created", sent_messages[1]["text"])
        self.assertIn("NEXT HUMAN ACTION:", sent_messages[2]["text"])
        self.assertIn("JARVIS MORNING REPORT", sent_messages[3]["text"])
        self.assertIn("Allowed commands:", sent_messages[4]["text"])

        # /resume removes STOP
        resume_reply = telegram_bot.dispatch_command("/resume", self.cfg, chat_id=self.allowed_chat)
        self.assertIn("removed", resume_reply.lower())
        self.assertFalse((self.tmp / "STOP").exists())

    def test_unknown_chat_id_rejected_on_approve_and_stop(self) -> None:
        pending_path = request_approval("post_public", "test", "Publish test clip", {"clip": "c.mp4"}, cfg=self.cfg)
        req_id = pending_path.stem
        sent_messages: list[dict] = []

        updates_queue = [
            {"update_id": 20, "message": {"chat": {"id": int(self.unknown_chat)}, "text": f"/approve {req_id}"}},
            {"update_id": 21, "message": {"chat": {"id": int(self.unknown_chat)}, "text": "/stop"}},
        ]

        def fake_urlopen(req, timeout=35):
            if req.full_url.endswith("/getUpdates"):
                return _FakeHTTPResp({"ok": True, "result": updates_queue})
            if req.full_url.endswith("/sendMessage"):
                sent_messages.append(json.loads(req.data.decode("utf-8")))
                return _FakeHTTPResp({"ok": True, "result": {}})
            raise AssertionError("Unexpected URL")

        logger = setup_logger("test.tg.reject", self.tmp / "logs" / "tg_reject.log")
        env = {"TELEGRAM_BOT_TOKEN": self.token, "TELEGRAM_CHAT_ID": self.allowed_chat}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with self.assertLogs("test.tg.reject", level="WARNING") as warn_logs:
                    out = telegram_bot.poll_once(self.cfg, offset=0, logger=logger)

        self.assertEqual(out["handled"], 0)
        self.assertEqual(out["rejected"], 2)
        self.assertEqual(sent_messages, [])
        self.assertTrue(pending_path.is_file(), "Unauthorized /approve must leave pending file untouched")
        self.assertFalse((self.tmp / "STOP").exists(), "Unauthorized /stop must not create STOP")
        self.assertNotIn(self.token, "\n".join(warn_logs.output))

    def test_token_redacted_from_error_logs_and_exceptions(self) -> None:
        def failing_urlopen(req, timeout=35):
            raise urllib.error.URLError(f"failed reaching https://api.telegram.org/bot{self.token}/getUpdates")

        logger = setup_logger("test.tg.redact", self.tmp / "logs" / "tg_redact.log")
        env = {"TELEGRAM_BOT_TOKEN": self.token, "TELEGRAM_CHAT_ID": self.allowed_chat}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=failing_urlopen):
                with self.assertLogs("test.tg.redact", level="ERROR") as err_logs:
                    with self.assertRaises(telegram_bot.TelegramBotError) as ctx:
                        telegram_bot.poll_once(self.cfg, offset=0, logger=logger)
                with self.assertRaises(telegram_bot.TelegramBotError):
                    telegram_bot.poll_once(self.cfg, offset=0, logger=logger)

        for handler in logger.handlers:
            handler.flush()
        err_str = str(ctx.exception)
        logged = "\n".join(err_logs.output)
        log_file_txt = (self.tmp / "logs" / "tg_redact.log").read_text(encoding="utf-8")
        for blob in (err_str, logged, log_file_txt):
            self.assertNotIn(self.token, blob)
            self.assertIn("[REDACTED]", blob)

    def test_status_survives_cleared_home_environment(self) -> None:
        sent_messages: list[dict] = []
        updates_queue = [
            {"update_id": 30, "message": {"chat": {"id": int(self.allowed_chat)}, "text": "/status"}},
        ]

        def fake_urlopen(req, timeout=35):
            if req.full_url.endswith("/getUpdates"):
                return _FakeHTTPResp({"ok": True, "result": updates_queue})
            if req.full_url.endswith("/sendMessage"):
                sent_messages.append(json.loads(req.data.decode("utf-8")))
                return _FakeHTTPResp({"ok": True, "result": {"message_id": len(sent_messages)}})
            raise AssertionError(f"Unexpected URL {req.full_url}")

        env = {"TELEGRAM_BOT_TOKEN": self.token, "TELEGRAM_CHAT_ID": self.allowed_chat}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    out = telegram_bot.poll_once(self.cfg, offset=0)

        self.assertEqual(out["handled"], 1)
        self.assertEqual(len(sent_messages), 1)
        self.assertIn("Proof Ladder:", sent_messages[0]["text"])
        self.assertNotIn("Could not determine home directory.", sent_messages[0]["text"])

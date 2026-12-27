"""Tests for post-approval executors and idempotent CLI / Telegram /approve execution."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from jarvis import approvals, executors, posts, telegram_bot
from jarvis.config import load_config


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


class PostApprovalExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_exec_test_"))
        self.cfg = _temp_cfg(self.tmp)
        self._offline_patch = mock.patch("jarvis.executors.is_offline_first", return_value=False)
        self._offline_patch.start()

    def tearDown(self) -> None:
        self._offline_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_known_action_runs_executor_exactly_once_and_reapprove_is_idempotent(self) -> None:
        self.assertEqual(
            approvals.ALLOWED_ACTION_TYPES,
            ("post_public", "spend_money", "send_message", "use_login", "clean_safe_targets"),
        )
        clip_file = self.tmp / "drafts" / "clip_ready.mp4"
        clip_file.parent.mkdir(parents=True, exist_ok=True)
        clip_file.write_bytes(b"mp4data")

        pending_path = approvals.request_approval(
            "post_public",
            "test",
            "Publish highlight clip",
            {"clip_path": str(clip_file), "platform": "tiktok", "caption": "Watch this"},
            cfg=self.cfg,
        )
        req_id = pending_path.stem

        calls = 0
        orig_exec = executors.EXECUTORS["post_public"]

        def counted_exec(record, cfg):
            nonlocal calls
            calls += 1
            return orig_exec(record, cfg)

        res1 = approvals.approve_request(
            req_id,
            cfg=self.cfg,
            actor="telegram:123",
            registry={"post_public": counted_exec},
        )
        self.assertTrue(res1["ok"])
        self.assertTrue(res1["executed"])
        self.assertEqual(calls, 1)
        self.assertFalse(pending_path.exists())
        approved_path = self.tmp / "approvals" / "approved" / pending_path.name
        self.assertTrue(approved_path.is_file())
        saved = json.loads(approved_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "executed")
        self.assertTrue((self.tmp / "data" / "drafts" / f"{req_id}_post_kit.json").is_file())
        self.assertEqual(posts.list_posts(self.cfg)["count"], 1)

        # Re-approving the same ID must NOT run the executor a second time.
        res2 = approvals.approve_request(
            req_id,
            cfg=self.cfg,
            actor="telegram:123",
            registry={"post_public": counted_exec},
        )
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["executed"])
        self.assertTrue(res2["already_executed"])
        self.assertEqual(calls, 1)
        self.assertIn("not run twice", res2["message"].lower())

        # CLI --approve also moves and executes a pending post_public request
        pending_cli = approvals.request_approval(
            "post_public",
            "cli_test",
            "CLI publish",
            {"platform": "youtube_shorts", "caption": "CLI caption"},
            cfg=self.cfg,
        )
        cfg_file = self.tmp / "config.json"
        isolated = copy.deepcopy(self.cfg)
        isolated.pop("_resolved_paths", None)
        isolated.pop("_config_path", None)
        cfg_file.write_text(json.dumps(isolated, indent=2, default=str), encoding="utf-8")
        sub_env = {
            "JARVIS_CONFIG": str(cfg_file),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            "PATH": os.environ.get("PATH", os.defpath),
        }
        for win_key in ("SYSTEMROOT", "COMSPEC", "TEMP", "TMP"):
            if win_key in os.environ:
                sub_env[win_key] = os.environ[win_key]
        proc = subprocess.run(
            [sys.executable, "-m", "jarvis.approvals", "--approve", pending_cli.stem],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        cli_out = json.loads(proc.stdout)
        self.assertTrue(cli_out["executed"])
        self.assertFalse(pending_cli.exists())
        self.assertTrue((self.tmp / "approvals" / "approved" / pending_cli.name).is_file())

    def test_unimplemented_and_unknown_types_return_no_executor_without_faking_success(self) -> None:
        # 1) Unimplemented registered type (e.g. spend_money)
        p_spend = approvals.request_approval(
            "spend_money",
            "test",
            "Pay vendor $10",
            {"amount": 10},
            cfg=self.cfg,
        )
        reply = telegram_bot.dispatch_command(f"/approve {p_spend.stem}", self.cfg, chat_id="99887766")
        self.assertIn("no executor", reply.lower())
        self.assertIn("spend_money", reply)
        approved_spend = json.loads((self.tmp / "approvals" / "approved" / p_spend.name).read_text(encoding="utf-8"))
        self.assertNotEqual(approved_spend["status"], "executed")
        self.assertEqual(approved_spend["status"], "approved_no_executor")

        # 2) Completely unknown action_type
        p_unknown = self.tmp / "approvals" / "pending" / "20261207T000000Z_unknown_type_abc123.json"
        p_unknown.parent.mkdir(parents=True, exist_ok=True)
        p_unknown.write_text(
            json.dumps({"id": p_unknown.stem, "status": "pending", "action_type": "wire_funds", "payload": {}}),
            encoding="utf-8",
        )
        reply_unk = telegram_bot.dispatch_command(f"/approve {p_unknown.stem}", self.cfg, chat_id="99887766")
        self.assertIn("no executor", reply_unk.lower())
        self.assertIn("wire_funds", reply_unk)
        res_unk = approvals.approve_request(p_unknown.stem, cfg=self.cfg, actor="cli")
        self.assertFalse(res_unk["ok"])
        self.assertFalse(res_unk["executed"])
        self.assertEqual(res_unk["status"], "no_executor")

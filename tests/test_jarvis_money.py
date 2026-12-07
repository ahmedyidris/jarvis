"""Tests for jarvis/money.py SQLite ledger, CLI ./jarvis-money, and daily report/status integration."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

from jarvis import money, project_status, report
from jarvis.config import load_config


def _temp_cfg(base_dir: Path) -> dict:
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
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


class JarvisMoneyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_money_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_money_schema_campaign_clip_submit_and_empty_daily_line(self) -> None:
        # Empty state initializes data/money.db automatically and returns one clean empty line
        db_file = self.tmp / "data" / "money.db"
        self.assertFalse(db_file.exists())
        empty_line = money.daily_money_line(self.cfg)
        self.assertTrue(db_file.is_file())
        self.assertIn("nothing due today", empty_line.lower())
        self.assertIn("0 submitted unpaid", empty_line.lower())
        self.assertEqual(len(empty_line.splitlines()), 1)

        # Verify SQLite schema tables & columns exist
        with sqlite3.connect(str(db_file)) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(campaigns)").fetchall()}
        for required_col in (
            "id",
            "platform",
            "name",
            "rate_per_1k_views",
            "cap",
            "budget_remaining",
            "deadline",
            "submission_window_minutes",
            "required_hashtags",
            "required_disclosure",
            "audience_rule",
            "status",
        ):
            self.assertIn(required_col, cols)

        # Reject invalid status
        with self.assertRaises(ValueError):
            money.add_campaign(platform="whop", name="Bad status", status="paused", cfg=self.cfg)

        # Add campaign, list, show, attach clip, record submission
        now_fixed = datetime(2026, 12, 5, 13, 0, 0, tzinfo=timezone.utc)
        camp = money.add_campaign(
            platform="whop",
            name="Gaming Highlight Bounty",
            rate_per_1k_views=1.50,
            cap=500.0,
            budget_remaining=420.0,
            deadline="2026-12-05T20:00:00+00:00",
            submission_window_minutes=180,
            required_hashtags="#gaming #clips",
            required_disclosure="#ad",
            audience_rule="40% US/UK/CA/AU",
            status="open",
            cfg=self.cfg,
        )
        self.assertEqual(camp["status"], "open")
        self.assertEqual(len(money.list_campaigns(status="open", cfg=self.cfg)), 1)

        clip_file = self.tmp / "drafts" / "clip-highlight.mp4"
        clip_file.parent.mkdir(parents=True, exist_ok=True)
        clip_file.write_bytes(b"mp4")

        attached = money.add_clip(
            camp["id"],
            clip_file,
            attached_at="2026-12-05T12:30:00+00:00",
            cfg=self.cfg,
        )
        self.assertEqual(attached["status"], "attached")
        self.assertEqual(attached["campaign_id"], camp["id"])

        shown = money.show_campaign(camp["id"], cfg=self.cfg)
        self.assertEqual(len(shown["clips"]), 1)

        # Before submit: due today + window closing in <24h both show up cleanly
        pre_summary = money.get_daily_summary(self.cfg, now_dt=now_fixed)
        self.assertEqual(len(pre_summary["due_today"]), 1)
        self.assertGreaterEqual(len(pre_summary["closing_24h"]), 1)
        self.assertEqual(len(pre_summary["submitted_unpaid"]), 0)

        # Record submission with link, timestamp, and proof file
        proof_file = self.tmp / "proof.png"
        proof_file.write_bytes(b"png")
        sub = money.record_submission(
            attached["id"],
            submission_link="https://whop.com/submissions/123",
            proof_path=proof_file,
            submitted_at="2026-12-05T13:05:00+00:00",
            cfg=self.cfg,
        )
        self.assertEqual(sub["status"], "submitted")
        self.assertEqual(sub["submission_link"], "https://whop.com/submissions/123")
        self.assertEqual(sub["proof_path"], str(proof_file))

        # After submit (unpaid): shows submitted unpaid AND due today + closing deadline
        post_summary = money.get_daily_summary(self.cfg, now_dt=now_fixed)
        self.assertEqual(len(post_summary["submitted_unpaid"]), 1)
        self.assertEqual(post_summary["submitted_unpaid"][0]["clip_id"], attached["id"])

        # Mark paid clears submitted unpaid count
        paid = money.mark_paid(attached["id"], payout_amount=15.0, cfg=self.cfg)
        self.assertEqual(paid["status"], "paid")
        after_paid = money.get_daily_summary(self.cfg, now_dt=now_fixed)
        self.assertEqual(len(after_paid["submitted_unpaid"]), 0)

    def test_daily_money_line_in_report_status_and_jarvis_money_cli(self) -> None:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        future_in_3h = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()

        c_due = money.add_campaign(
            platform="tiktok",
            name="Creator Bounty Today",
            rate_per_1k_views=2.0,
            deadline=future_in_3h,
            submission_window_minutes=120,
            status="open",
            cfg=self.cfg,
        )
        clip = money.add_clip(c_due["id"], self.tmp / "clip1.mp4", cfg=self.cfg)
        money.record_submission(
            clip["id"],
            submission_link="https://example.com/post/1",
            proof_path=self.tmp / "proof1.png",
            cfg=self.cfg,
        )

        # Verify both ./jarvis-report and ./jarvis-status include the exact daily money line
        rep = report.generate_report(self.cfg)
        rep_txt = report.format_report(rep)
        self.assertIn("Creator Bounty Today", rep_txt)
        self.assertIn("submitted unpaid (1)", rep_txt)
        self.assertIn("closing <24h=", rep_txt)

        st = project_status.collect_project_status(
            self.cfg,
            test_count_override=26,
            meminfo_override={"total_mb": 14458, "free_mb": 400, "available_mb": 3500},
            today_str=today_str,
        )
        st_txt = project_status.format_project_status(st)
        self.assertIn("Creator Bounty Today", st_txt)
        self.assertIn("submitted unpaid (1)", st_txt)
        self.assertIn("closing <24h=", st_txt)

        # CLI ./jarvis-money syntax + end-to-end subcommand round-trip under isolated cfg
        money_sh = Path(__file__).resolve().parents[1] / "jarvis-money"
        self.assertTrue(money_sh.is_file())
        if os.name != "nt":
            syn = subprocess.run(["bash", "-n", str(money_sh)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, syn.stderr)

        with mock.patch("jarvis.money.load_config", return_value=self.cfg):
            buf: list[str] = []
            with mock.patch("builtins.print", side_effect=lambda s: buf.append(str(s))):
                self.assertEqual(
                    money.main(
                        [
                            "campaign",
                            "add",
                            "--platform",
                            "youtube",
                            "--name",
                            "Shorts Test",
                            "--rate",
                            "1.2",
                            "--deadline",
                            today_str,
                            "--status",
                            "open",
                        ]
                    ),
                    0,
                )
                camp_out = json.loads(buf[-1])
                self.assertEqual(money.main(["campaign", "list"]), 0)
                self.assertEqual(money.main(["campaign", "show", camp_out["id"]]), 0)
                self.assertEqual(money.main(["clip", "add", camp_out["id"], str(self.tmp / "c2.mp4")]), 0)
                clip_out = json.loads(buf[-1])
                self.assertEqual(
                    money.main(["submit", clip_out["id"], "--link", "https://yt.example/1", "--proof", str(self.tmp / "p2.png")]),
                    0,
                )
                self.assertEqual(money.main(["status"]), 0)
            self.assertIn("Shorts Test", buf[-1])
            self.assertIn("submitted unpaid", buf[-1])

    def test_standalone_finished_clip_allows_null_campaign_and_migrates_legacy_db(self) -> None:
        db_file = self.tmp / "data" / "money.db"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        # Seed a legacy clips table where campaign_id was NOT NULL.
        with sqlite3.connect(str(db_file)) as conn:
            conn.executescript(
                """
                CREATE TABLE campaigns (
                    id TEXT PRIMARY KEY, platform TEXT NOT NULL, name TEXT NOT NULL,
                    rate_per_1k_views REAL NOT NULL DEFAULT 0.0, cap REAL, budget_remaining REAL,
                    deadline TEXT, submission_window_minutes INTEGER,
                    required_hashtags TEXT NOT NULL DEFAULT '', required_disclosure TEXT NOT NULL DEFAULT '',
                    audience_rule TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE clips (
                    id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, clip_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'attached', attached_at TEXT NOT NULL,
                    submission_link TEXT, submitted_at TEXT, proof_path TEXT,
                    payout_amount REAL DEFAULT 0.0, paid_at TEXT
                );
                """
            )

        finished_clip = self.tmp / "drafts" / "clip_1_abcd1234.mp4"
        finished_clip.parent.mkdir(parents=True, exist_ok=True)
        finished_clip.write_bytes(b"mp4")

        row = money.record_finished_clip(finished_clip, campaign_id=None, cfg=self.cfg)
        self.assertIsNone(row["campaign_id"])
        self.assertEqual(row["clip_path"], str(finished_clip))
        self.assertEqual(row["status"], "attached")
        self.assertEqual(money.list_campaigns(cfg=self.cfg), [])

        # Re-recording the same standalone clip path stays idempotent.
        row_again = money.record_finished_clip(finished_clip, cfg=self.cfg)
        self.assertEqual(row_again["id"], row["id"])
        unassigned = money.list_clips(unassigned_only=True, cfg=self.cfg)
        self.assertEqual(len(unassigned), 1)
        self.assertIn("0 submitted unpaid", money.daily_money_line(self.cfg).lower())

    def test_proof_ladder_in_status_and_morning_report(self) -> None:
        from jarvis import posts as posts_mod

        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "data" / "clip_batch_manifest_20261206T000000Z.json").write_text("{}", encoding="utf-8")
        camp_dir = self.tmp / "campaigns" / "demo"
        camp_dir.mkdir(parents=True, exist_ok=True)
        (camp_dir / "clips.json").write_text(json.dumps({"ready_count": 2}), encoding="utf-8")

        st_txt = project_status.format_project_status(project_status.collect_project_status(self.cfg, skip_tests=True, test_count_override=0))
        rep_txt = report.format_report(report.generate_report(self.cfg))
        for txt in (st_txt, rep_txt):
            self.assertIn("pipeline runs: 2", txt)
            self.assertIn("real campaign clip made: yes", txt)
            self.assertIn("posted: 0", txt)
            self.assertIn("NEXT HUMAN ACTION: post one clip", txt)
        self.assertNotIn("% passing", st_txt)
        self.assertNotIn("% verified", st_txt)
        self.assertNotIn("%/", st_txt)

        p = posts_mod.add_post("clip1.mp4", "tiktok", cfg=self.cfg)
        posts_mod.record_views(p["id"], 250, cfg=self.cfg)
        c = money.add_campaign(platform="whop", name="Demo", cfg=self.cfg)
        cl = money.add_clip(c["id"], self.tmp / "c1.mp4", cfg=self.cfg)
        money.record_submission(cl["id"], submission_link="https://example.com/1", cfg=self.cfg)
        money.mark_paid(cl["id"], payout_amount=10.0, cfg=self.cfg)

        ladder = money.get_proof_ladder(self.cfg)
        self.assertEqual((ladder["posted"], ladder["submitted"], ladder["views_counted"], ladder["paid"]), (1, 1, 250, 1))


if __name__ == "__main__":
    unittest.main()

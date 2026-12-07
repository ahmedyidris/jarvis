"""Offline unit tests for Stage 6 gated self-improvement proposal runner & sandbox verification."""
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
import urllib.request

from jarvis import approvals, project_status, queue as task_queue, self_improve
from jarvis.brain import resolve_provider_health_path
from jarvis.config import load_config
from jarvis.safety import KillSwitchActiveError, append_action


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


class SelfImproveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_si_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stop_file_aborts_immediately_without_creating_proposal(self) -> None:
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        with self.assertRaises(KillSwitchActiveError):
            self_improve.run_proposal_cycle(self.cfg, use_llm=False)
        self.assertEqual(self_improve.list_proposals(self.cfg), [])

    def test_proposal_drafts_artifacts_redacts_secrets_and_never_touches_live_files(self) -> None:
        # Prepare a failed task + runner error log + daemon error log containing synthetic secrets
        t = task_queue.add("Analyze revenue report", cfg=self.cfg)
        claimed = task_queue.next(cfg=self.cfg)
        task_queue.fail(claimed["id"], "Crash using token gsk_secret_should_redact_999999", cfg=self.cfg)

        runner_log = self.tmp / "logs" / "runner" / "runner_2026-12-07.log"
        runner_log.parent.mkdir(parents=True, exist_ok=True)
        runner_log.write_text(
            json.dumps({"action": "shell", "status": "failed", "detail": {"err": "AIzaFakeSecretKey1234567890"}}) + "\n",
            encoding="utf-8",
        )
        daemon_log = self.tmp / "logs" / "daemon.log"
        daemon_log.write_text("2026-12-07 ERROR worker crashed on Bearer my_secret_bearer_token_999\n", encoding="utf-8")
        append_action(
            action="worker_run",
            risk_level="safe_local",
            status="failed",
            detail={"api_key": "must_redact", "note": "gsk_another_secret_token_888"},
            cfg=self.cfg,
        )

        # Simulate cooling providers -> deterministic offline fallback
        hp = resolve_provider_health_path(self.cfg)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(
            json.dumps(
                {
                    "gemini": {"date": "2026-12-07", "calls_today": 1, "consecutive_failures": 3, "cooldown_until_epoch": 9999999999.0},
                    "groq": {"date": "2026-12-07", "calls_today": 1, "consecutive_failures": 3, "cooldown_until_epoch": 9999999999.0},
                }
            ),
            encoding="utf-8",
        )

        # Even if LLM output proposes touching approvals.py, validate_patch_diff MUST reject it
        unsafe_patch = "--- a/jarvis/approvals.py\n+++ b/jarvis/approvals.py\n@@ -1 +1 @@\n-x\n+y\n"
        approvals_before = Path(approvals.__file__).read_bytes()

        res = self_improve.run_proposal_cycle(self.cfg, use_llm=True, patch_diff=unsafe_patch)
        self.assertTrue(res["ok"])
        self.assertTrue(res["created"])
        prop = res["proposal"]
        prop_dir = Path(res["proposal_dir"])
        self.assertTrue((prop_dir / "proposal.json").is_file())
        self.assertTrue((prop_dir / "summary.md").is_file())
        self.assertFalse((prop_dir / "patch.diff").exists())  # unsafe diff rejected
        self.assertFalse(prop["has_patch"])
        self.assertEqual(prop["source_mode"], "deterministic_fallback")

        # Secrets must be redacted in every generated file
        combined = (prop_dir / "proposal.json").read_text(encoding="utf-8") + (prop_dir / "summary.md").read_text(encoding="utf-8")
        self.assertNotIn("gsk_secret_should_redact_999999", combined)
        self.assertNotIn("AIzaFakeSecretKey1234567890", combined)
        self.assertNotIn("my_secret_bearer_token_999", combined)
        self.assertNotIn("gsk_another_secret_token_888", combined)

        # Live approvals.py and repository files untouched
        self.assertEqual(Path(approvals.__file__).read_bytes(), approvals_before)

        # Immediate re-run on unchanged failure avoids duplicates cleanly
        dup_res = self_improve.run_proposal_cycle(self.cfg, use_llm=False)
        self.assertTrue(dup_res["ok"])
        self.assertFalse(dup_res["created"])
        self.assertEqual(dup_res["reason"], "duplicate_signal")

    @unittest.skipIf(shutil.which("patch") is None, "patch binary required for diff application test")
    def test_sandbox_verification_applies_patch_in_isolated_temp_copy_and_preserves_live_repo(self) -> None:
        # Build a miniature repo inside self.tmp (never touching real ~/jarvis/jarvis/)
        (self.tmp / "jarvis").mkdir(parents=True, exist_ok=True)
        (self.tmp / "tests").mkdir(parents=True, exist_ok=True)
        (self.tmp / "jarvis" / "__init__.py").write_text("", encoding="utf-8", newline="\n")
        target_mod = self.tmp / "jarvis" / "sample_helper.py"
        target_mod.write_text("def value():\n    return 1\n", encoding="utf-8", newline="\n")
        test_file = self.tmp / "tests" / "test_sample_helper.py"
        test_file.write_text(
            "import unittest\nfrom jarvis.sample_helper import value\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_v(self):\n"
            "        self.assertEqual(value(), 2)\n",
            encoding="utf-8",
        )

        # Failure task triggers proposal + safe patch fixing value() -> 2
        task = task_queue.add("Fix helper value", cfg=self.cfg)
        task_queue.next(cfg=self.cfg)
        task_queue.fail(task["id"], "AssertionError: 1 != 2", cfg=self.cfg)

        safe_diff = (
            "--- a/jarvis/sample_helper.py\n"
            "+++ b/jarvis/sample_helper.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def value():\n"
            "-    return 1\n"
            "+    return 2\n"
        )
        res = self_improve.run_proposal_cycle(self.cfg, use_llm=False, patch_diff=safe_diff)
        self.assertTrue(res["created"])
        prop_id = res["proposal"]["id"]
        self.assertTrue((Path(res["proposal_dir"]) / "patch.diff").is_file())

        ver = self_improve.verify_proposal_in_sandbox(
            prop_id,
            self.cfg,
            pytest_args=["tests/test_sample_helper.py"],
        )
        self.assertTrue(ver["ok"], ver)
        self.assertEqual(ver["returncode"], 0)
        # Live source file in self.tmp/jarvis MUST STILL have original content ("return 1")!
        self.assertEqual(target_mod.read_text(encoding="utf-8"), "def value():\n    return 1\n")

        loaded = self_improve.get_proposal(prop_id, self.cfg)
        self.assertTrue(loaded["sandbox_verified"]["ok"])

    def test_cli_jarvis_propose_config_defaults_and_status_visibility(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        raw_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            raw_cfg.get("self_improve"),
            {"enabled": False, "max_proposals_per_day": 2},
        )
        jobs = raw_cfg.get("scheduler", {}).get("jobs", [])
        nightly = [
            j
            for j in jobs
            if j.get("name") == "nightly_self_improve_proposals"
            or j.get("id") == "nightly_self_improve_proposals"
        ]
        self.assertEqual(len(nightly), 1)
        self.assertIs(nightly[0].get("enabled"), False)

        # Write isolated temp config JSON for ./jarvis-propose subprocesses
        isolated_cfg = copy.deepcopy(raw_cfg)
        isolated_cfg["paths"] = {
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
        cfg_file.write_text(json.dumps(isolated_cfg, indent=2), encoding="utf-8")

        # Seed one failed task signal so ./jarvis-propose run --no-llm creates 1 pending proposal
        t = task_queue.add("Verify daily status summary", cfg=self.cfg)
        claimed = task_queue.next(cfg=self.cfg)
        self.assertIsNotNone(claimed)
        task_queue.fail(claimed["id"], "Transient failure in runner step", cfg=self.cfg)

        # Before running CLI, status should report 0 pending without network calls
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")):
            st_before = project_status.collect_project_status(
                self.cfg,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
            )
            txt_before = project_status.format_project_status(st_before)
        self.assertEqual(st_before["proposals"]["pending"], 0)
        self.assertIn("Proposals: 0 pending", txt_before)

        env = dict(os.environ)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(repo_root)
        cli = str(repo_root / "jarvis-propose")
        cli_cmd = [sys.executable, "-m", "jarvis.self_improve"] if os.name == "nt" else [cli]

        run_proc = subprocess.run(
            [*cli_cmd, "run", "--no-llm"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(run_proc.returncode, 0, run_proc.stderr)
        run_data = json.loads(run_proc.stdout)
        prop_id = (
            run_data.get("proposal_id")
            or run_data.get("id")
            or (run_data.get("proposal") or {}).get("id")
        )
        self.assertTrue(prop_id, f"Missing proposal id in {run_data!r}")

        list_proc = subprocess.run(
            [*cli_cmd, "list"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(list_proc.returncode, 0, list_proc.stderr)
        self.assertIn(prop_id, list_proc.stdout)

        show_proc = subprocess.run(
            [*cli_cmd, "show", prop_id],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(show_proc.returncode, 0, show_proc.stderr)
        self.assertIn(prop_id, show_proc.stdout)

        # After proposal creation, ./jarvis-status helper shows 1 pending without network calls
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")):
            st_after = project_status.collect_project_status(
                self.cfg,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
            )
            txt_after = project_status.format_project_status(st_after)
        self.assertEqual(st_after["proposals"]["pending"], 1)
        self.assertIn("Proposals: 1 pending", txt_after)

        # STOP kill switch forces exit code 2 and status == "stopped"
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        stop_proc = subprocess.run(
            [*cli_cmd, "run", "--no-llm"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(stop_proc.returncode, 2, stop_proc.stderr)
        stop_out = json.loads((stop_proc.stdout or stop_proc.stderr).strip())
        self.assertEqual(stop_out.get("status"), "stopped")


if __name__ == "__main__":
    unittest.main()

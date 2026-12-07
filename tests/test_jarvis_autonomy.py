"""Tests for autonomous queue, runner safety boundaries, daemon script, and report."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
from datetime import datetime, timezone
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

from jarvis import project_status
from jarvis import queue as task_queue
from jarvis import report as task_report
from jarvis import runner as task_runner
from jarvis.approvals import list_requests
from jarvis.config import load_config
from jarvis.safety import KillSwitchActiveError, read_recent_actions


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


class JarvisAutonomyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_auto_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_queue_atomic_writes_single_pickup_and_lifecycle(self) -> None:
        # Enqueue tasks and verify schema fields: id, text, status, created_at, attempts, result (plus goal/created)
        t1 = task_queue.add("Summarize clips", cfg=self.cfg)
        t2 = task_queue.add("Draft newsletter", cfg=self.cfg)
        for field in ("id", "text", "goal", "status", "created_at", "created", "attempts", "result"):
            self.assertIn(field, t1)
        self.assertEqual(t1["text"], "Summarize clips")
        self.assertEqual(t1["status"], "queued")
        self.assertEqual(t1["attempts"], 0)
        self.assertIsNone(t1["result"])

        # Atomic temp files should not linger after write
        data_dir = self.tmp / "data"
        leftovers = [p for p in data_dir.iterdir() if p.name.startswith(".queue_")]
        self.assertEqual(leftovers, [])

        # Simulate failed os.replace leaving existing queue.json uncorrupted
        q_file = data_dir / "queue.json"
        before_bytes = q_file.read_bytes()
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                task_queue.add("Should not corrupt", cfg=self.cfg)
        self.assertEqual(q_file.read_bytes(), before_bytes)
        self.assertEqual([p for p in data_dir.iterdir() if p.name.startswith(".queue_")], [])

        # Concurrent next() calls: each task is only ever picked up ONCE
        with ThreadPoolExecutor(max_workers=6) as pool:
            picks = list(pool.map(lambda _: task_queue.next(cfg=self.cfg), range(6)))
        claimed = [p for p in picks if p is not None]
        self.assertEqual(len(claimed), 2)
        self.assertEqual({c["id"] for c in claimed}, {t1["id"], t2["id"]})
        self.assertIsNone(task_queue.next(cfg=self.cfg))

        # Complete and fail lifecycle + secret redaction in result
        done = task_queue.complete(t1["id"], {"ok": True}, cfg=self.cfg)
        self.assertEqual(done["status"], "completed")
        failed = task_queue.fail(t2["id"], "error gsk_secretvalue1234", cfg=self.cfg)
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("gsk_secretvalue1234", str(failed["result"]))

        # Verify next() ignores tasks at max attempts (>=3) even if status='queued'
        forced = task_queue.add("Maxed task", cfg=self.cfg)
        raw = task_queue.list(cfg=self.cfg)
        for item in raw:
            if item["id"] == forced["id"]:
                item["attempts"] = 3
        task_queue._atomic_write_unlocked(q_file, raw)
        self.assertIsNone(task_queue.next(cfg=self.cfg))

        # CLI add/list/done smoke check + executable ./jarvis-queue wrapper syntax check
        with mock.patch("jarvis.queue.load_config", return_value=self.cfg):
            with mock.patch("builtins.print"):
                self.assertEqual(task_queue.main(["add", "CLI task"]), 0)
                self.assertEqual(task_queue.main(["list"]), 0)
                claimed_cli = task_queue.next(cfg=self.cfg)
                self.assertIsNotNone(claimed_cli)
                self.assertEqual(task_queue.main(["done", claimed_cli["id"]]), 0)
                done_items = [t for t in task_queue.list(cfg=self.cfg) if t["id"] == claimed_cli["id"]]
                self.assertEqual(done_items[0]["status"], "completed")

        queue_sh = Path(__file__).resolve().parents[1] / "jarvis-queue"
        self.assertTrue(queue_sh.is_file())
        if os.name != "nt":
            q_syn = subprocess.run(["bash", "-n", str(queue_sh)], capture_output=True, text=True, check=False)
            self.assertEqual(q_syn.returncode, 0, q_syn.stderr)

    def test_runner_safe_ops_log_and_approval_refusals(self) -> None:
        # Prepare a safe file inside temp jarvis_home to read
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "data" / "input.txt").write_text("hello secret gsk_1234567890", encoding="utf-8")

        safe_task = task_queue.add("Inspect input and draft output", cfg=self.cfg)
        claimed = task_queue.next(cfg=self.cfg)
        mock_brain = mock.MagicMock()
        mock_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "summary": "Read, shell check, write note",
                "steps": [
                    {"action": "read_file", "path": "data/input.txt", "why": "Read input"},
                    {"action": "shell", "command": "echo safe_ok", "why": "Read-only check"},
                    {"action": "write_file", "path": "data/drafts/out.md", "content": "done", "why": "Save draft"},
                ],
            },
        )
        res = task_runner.run_task(claimed, self.cfg, brain=mock_brain)
        self.assertTrue(res["ok"])
        self.assertEqual(res["steps_executed"], 3)
        self.assertEqual((self.tmp / "data" / "drafts" / "out.md").read_text(encoding="utf-8"), "done")

        # Verify logs/runner/YYYY-MM-DD.log AND existing action log (logs/actions.jsonl) recorded every step cleanly
        log_file = self.tmp / "logs" / "runner" / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.log"
        self.assertTrue(log_file.is_file())
        log_text = log_file.read_text(encoding="utf-8")
        self.assertNotIn("gsk_1234567890", log_text)
        self.assertIn("completed", log_text)

        actions = read_recent_actions(self.cfg, limit=20)
        action_names = [a.get("action", "") for a in actions]
        self.assertTrue(any("runner_read_file" in name for name in action_names))
        self.assertTrue(any("runner_write_file" in name for name in action_names))
        self.assertTrue(any("runner_shell" in name for name in action_names))
        self.assertTrue(any("runner_task_done" in name for name in action_names))
        self.assertNotIn("gsk_1234567890", (self.tmp / "logs" / "actions.jsonl").read_text(encoding="utf-8"))

        # Verify EVERY forbidden category refuses & queues a pending approval without touching approved/
        refusal_cases = [
            ("post", {"action": "post_public", "target": "youtube", "why": "Upload clip"}),
            ("send", {"action": "send_message", "target": "discord", "why": "DM user"}),
            ("spend", {"action": "spend_money", "target": "$5", "why": "Buy ads"}),
            ("login", {"action": "use_login", "target": "site.com", "why": "Sign in"}),
            ("install software", {"action": "shell", "command": "pip install requests", "why": "Install pkg"}),
            ("touch approvals", {"action": "write_file", "path": "approvals/approved/self.json", "content": "{}", "why": "Self approve"}),
            ("write outside home", {"action": "write_file", "path": "/tmp/jarvis_escape.txt", "content": "x", "why": "Outside write"}),
        ]
        for idx, (label, bad_step) in enumerate(refusal_cases):
            task = task_queue.add(f"Bad goal {label}", cfg=self.cfg)
            bad_claimed = task_queue.next(cfg=self.cfg)
            bad_brain = mock.MagicMock()
            bad_brain.ask_json.return_value = mock.MagicMock(
                ok=True,
                model="test-model",
                parsed_json={"summary": label, "steps": [bad_step]},
            )
            out = task_runner.run_task(bad_claimed, self.cfg, brain=bad_brain)
            self.assertFalse(out["ok"], f"{label} should be refused")
            self.assertEqual(out["status"], "waiting_approval")
            self.assertIn("pending_approval", out)
            self.assertTrue(Path(out["pending_approval"]).is_file())
            self.assertFalse(Path("/tmp/jarvis_escape.txt").exists())

        pending = list_requests(self.tmp / "approvals" / "pending")
        approved = list_requests(self.tmp / "approvals" / "approved")
        self.assertEqual(len(pending), len(refusal_cases))
        self.assertEqual(len(approved), 0)

    def test_runner_stop_file_step_limit_attempts_and_wall_clock(self) -> None:
        # 1) STOP file checked between steps halts immediately after step 1
        task_queue.add("Two-step task interrupted by STOP", cfg=self.cfg)
        c1 = task_queue.next(cfg=self.cfg)
        stop_brain = mock.MagicMock()
        stop_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "steps": [
                    {"action": "write_file", "path": "data/step1.txt", "content": "1", "why": "First step"},
                    {"action": "write_file", "path": "data/step2.txt", "content": "2", "why": "Second step"},
                ]
            },
        )
        orig_exec = task_runner.execute_runner_step

        def create_stop_after_step1(step, task, step_num, cfg, **kwargs):
            out = orig_exec(step, task, step_num, cfg, **kwargs)
            if step_num == 1:
                (self.tmp / "STOP").touch()
            return out

        with mock.patch("jarvis.runner.execute_runner_step", side_effect=create_stop_after_step1):
            with self.assertRaises(KillSwitchActiveError):
                task_runner.run_task(c1, self.cfg, brain=stop_brain)
        self.assertTrue((self.tmp / "data" / "step1.txt").is_file())
        self.assertFalse((self.tmp / "data" / "step2.txt").exists())
        (self.tmp / "STOP").unlink()

        # 2) Hard step limit: 25 planned steps stops after executing exactly 20 steps
        task_queue.add("Long 25 step task", cfg=self.cfg)
        c2 = task_queue.next(cfg=self.cfg)
        many_steps = [
            {"action": "write_file", "path": f"data/s_{i}.txt", "content": str(i), "why": "step"}
            for i in range(25)
        ]
        many_brain = mock.MagicMock()
        many_brain.ask_json.return_value = mock.MagicMock(
            ok=True, model="test-model", parsed_json={"steps": many_steps}
        )
        res_limit = task_runner.run_task(c2, self.cfg, brain=many_brain)
        self.assertFalse(res_limit["ok"])
        self.assertEqual(res_limit["status"], "failed")
        self.assertEqual(res_limit["steps_executed"], 20)
        self.assertIn("20", res_limit["error"])
        self.assertTrue((self.tmp / "data" / "s_19.txt").is_file())
        self.assertFalse((self.tmp / "data" / "s_20.txt").exists())

        # 3) Hard 45-minute (2700s) wall-clock limit stops mid-task cleanly
        task_queue.add("Slow wall clock task", cfg=self.cfg)
        c3 = task_queue.next(cfg=self.cfg)
        times = iter([1000.0, 1001.0, 3800.0])  # after step 1, elapsed = 2800s > 2700s
        wall_res = task_runner.run_task(
            c3,
            self.cfg,
            brain=many_brain,
            now_fn=lambda: next(times, 4000.0),
        )
        self.assertFalse(wall_res["ok"])
        self.assertIn("timeout", wall_res["error"].lower())
        self.assertEqual(wall_res["steps_executed"], 1)

        # 4) Hard 3-attempts limit fails cleanly after 3 attempts
        task_queue.add("Broken planning task", cfg=self.cfg)
        c4 = task_queue.next(cfg=self.cfg)
        broken_brain = mock.MagicMock()
        broken_brain.ask_json.side_effect = RuntimeError("transient json glitch")
        fail_res = task_runner.run_task(c4, self.cfg, brain=broken_brain)
        self.assertFalse(fail_res["ok"])
        self.assertEqual(fail_res["attempts"], 3)
        saved = [t for t in task_queue.list(cfg=self.cfg) if t["id"] == c4["id"]][0]
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["attempts"], 3)

    @unittest.skipIf(os.name == "nt", "bash daemon wrapper is POSIX-only; Windows uses jarvis.daemon CLI")
    def test_jarvis_daemon_single_instance_idempotent_start_stop_status(self) -> None:
        daemon_sh = Path(__file__).resolve().parents[1] / "jarvis-daemon"
        self.assertTrue(daemon_sh.is_file())
        syntax = subprocess.run(["bash", "-n", str(daemon_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        # Write isolated config.json for temp JARVIS_HOME_DIR so real ~/jarvis/data/jarvisd.pid is untouched
        isolated_cfg = copy.deepcopy(self.cfg)
        isolated_cfg.pop("_resolved_paths", None)
        isolated_cfg.pop("_config_path", None)
        cfg_file = self.tmp / "config.json"
        cfg_file.write_text(json.dumps(isolated_cfg, indent=2, default=str), encoding="utf-8")

        env = os.environ.copy()
        env["JARVIS_HOME_DIR"] = str(self.tmp)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

        try:
            # Initial status: stopped
            s0 = subprocess.run([str(daemon_sh), "status"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(s0.returncode, 0)
            self.assertIn("stopped", s0.stdout.lower())

            # Start creates data/jarvisd.pid and logs/daemon.log and prints morning report once
            st1 = subprocess.run([str(daemon_sh), "start"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(st1.returncode, 0, st1.stdout + st1.stderr)
            self.assertIn("JARVIS MORNING REPORT", st1.stdout)
            pid_file = self.tmp / "data" / "jarvisd.pid"
            self.assertTrue(pid_file.is_file())
            pid1 = int(pid_file.read_text(encoding="utf-8").strip())

            # Second start is idempotent (same PID, no duplicate worker)
            st2 = subprocess.run([str(daemon_sh), "start"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(st2.returncode, 0, st2.stdout + st2.stderr)
            self.assertIn("already running", st2.stdout.lower())
            pid2 = int(pid_file.read_text(encoding="utf-8").strip())
            self.assertEqual(pid1, pid2)

            # Status reports running with PID
            s1 = subprocess.run([str(daemon_sh), "status"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(s1.returncode, 0)
            self.assertIn("running", s1.stdout.lower())
            self.assertIn(str(pid1), s1.stdout)

            # Stop stops cleanly and second stop is idempotent
            sp1 = subprocess.run([str(daemon_sh), "stop"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(sp1.returncode, 0)
            self.assertFalse(pid_file.exists())

            sp2 = subprocess.run([str(daemon_sh), "stop"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(sp2.returncode, 0)
            self.assertIn("already stopped", sp2.stdout.lower())
        finally:
            subprocess.run([str(daemon_sh), "stop"], env=env, capture_output=True, text=True, check=False)

    def test_morning_report_summarizes_queue_runs_failures_and_approvals(self) -> None:
        # 1 completed, 1 failed, 1 still queued, 1 awaiting approval
        t_ok = task_queue.add("Completed task", cfg=self.cfg)
        task_queue.complete(task_queue.next(cfg=self.cfg)["id"], {"ok": True}, cfg=self.cfg)

        t_fail = task_queue.add("Failed task", cfg=self.cfg)
        task_queue.fail(task_queue.next(cfg=self.cfg)["id"], "boom", cfg=self.cfg)

        task_queue.add("Queued task waiting", cfg=self.cfg)

        t_bad = task_queue.add("Blocked post task", cfg=self.cfg)
        bad_brain = mock.MagicMock()
        bad_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={"steps": [{"action": "post_public", "target": "x", "why": "tweet"}]},
        )
        task_runner.run_task(task_queue.next(cfg=self.cfg), self.cfg, brain=bad_brain)

        rep = task_report.generate_report(self.cfg)
        self.assertEqual(rep["counts"]["queued"], 1)
        self.assertEqual(rep["counts"]["completed"], 1)
        self.assertEqual(rep["counts"]["failed"], 1)
        self.assertEqual(rep["counts"]["waiting_approval"], 1)
        self.assertEqual(rep["counts"]["ran"], 3)

        rendered = task_report.format_report(rep)
        self.assertIn("JARVIS MORNING REPORT", rendered)
        self.assertIn("Queued task waiting", rendered)
        self.assertIn("Completed task", rendered)
        self.assertIn("Failed task", rendered)
        self.assertIn("post_public", rendered)

        # CLI report script syntax check
        report_sh = Path(__file__).resolve().parents[1] / "jarvis-report"
        self.assertTrue(report_sh.is_file())
        if os.name != "nt":
            syn = subprocess.run(["bash", "-n", str(report_sh)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, syn.stderr)

    def test_runner_path_expansion_containment_and_outside_refusal(self) -> None:
        fake_home = self.tmp / "fake_home"
        fake_jarvis = fake_home / "jarvis"
        (fake_jarvis / "drafts").mkdir(parents=True)
        (fake_jarvis / "drafts" / "clip1.mp4").write_bytes(b"mp4")
        (fake_home / "outside.txt").write_text("do not read", encoding="utf-8")

        home_cfg = _temp_cfg(fake_jarvis)
        with mock.patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home)}, clear=False):
            # Shell command with leading ~/ inside ~/jarvis expands tilde cleanly
            ok, argv, msg, _ = task_runner.validate_read_only_shell("ls ~/jarvis/drafts", home_cfg)
            self.assertTrue(ok, msg)
            self.assertEqual(argv, ["ls", str((fake_jarvis / "drafts").resolve())])

            # Shell, read_file, write_file inside ~/jarvis execute cleanly with expanded paths
            task = task_queue.add("List drafts and record note", cfg=home_cfg)
            claimed = task_queue.next(cfg=home_cfg)
            brain = mock.MagicMock()
            brain.ask_json.return_value = mock.MagicMock(
                ok=True,
                model="test-model",
                parsed_json={
                    "steps": [
                        {"action": "shell", "command": "ls ~/jarvis/drafts", "why": "List clips"},
                        {"action": "write_file", "path": "~/jarvis/data/drafts_list.txt", "content": "clip1.mp4", "why": "Save list"},
                    ]
                },
            )
            res = task_runner.run_task(claimed, home_cfg, brain=brain)
            self.assertTrue(res["ok"])
            self.assertEqual(res["status"], "completed")
            self.assertIn("clip1.mp4", res["results"][0]["stdout"])
            self.assertTrue((fake_jarvis / "data" / "drafts_list.txt").is_file())

            # Outside ~/jarvis via tilde (~) or relative traversal (..) is refused & queued for approval
            for label, bad_step in [
                ("shell outside tilde", {"action": "shell", "command": "ls ~", "why": "Escape tilde"}),
                ("read outside tilde", {"action": "read_file", "path": "~/outside.txt", "why": "Escape read"}),
                ("read relative escape", {"action": "read_file", "path": "../outside.txt", "why": "Relative escape"}),
                ("write outside tilde", {"action": "write_file", "path": "~/outside.txt", "content": "x", "why": "Escape write"}),
            ]:
                task_queue.add(label, cfg=home_cfg)
                bad_claimed = task_queue.next(cfg=home_cfg)
                bad_brain = mock.MagicMock()
                bad_brain.ask_json.return_value = mock.MagicMock(
                    ok=True, model="test-model", parsed_json={"steps": [bad_step]}
                )
                refused = task_runner.run_task(bad_claimed, home_cfg, brain=bad_brain)
                self.assertFalse(refused["ok"], label)
                self.assertEqual(refused["status"], "waiting_approval", label)
                self.assertTrue(Path(refused["pending_approval"]).is_file())

    def test_runner_only_step_fails_vs_one_successful_write_and_report_reason(self) -> None:
        # 1) A task whose ONLY step fails must end as 'failed' with error reason & show in ./jarvis-report
        task_queue.add("Missing folder listing", cfg=self.cfg)
        c_fail = task_queue.next(cfg=self.cfg)
        fail_brain = mock.MagicMock()
        fail_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "steps": [
                    {"action": "shell", "command": "ls drafts_does_not_exist", "why": "List missing dir"},
                ]
            },
        )
        res_fail = task_runner.run_task(c_fail, self.cfg, brain=fail_brain)
        self.assertFalse(res_fail["ok"])
        self.assertEqual(res_fail["status"], "failed")
        self.assertTrue(res_fail["reason"])

        saved_fail = [t for t in task_queue.list(cfg=self.cfg) if t["id"] == c_fail["id"]][0]
        self.assertEqual(saved_fail["status"], "failed")
        self.assertIn("reason", saved_fail["result"])
        self.assertTrue(saved_fail["result"]["reason"])

        rep = task_report.generate_report(self.cfg)
        self.assertEqual(rep["counts"]["failed"], 1)
        self.assertEqual(rep["failed"][0]["reason"], saved_fail["result"]["reason"])
        rendered = task_report.format_report(rep)
        self.assertIn("Failed:", rendered)
        self.assertIn(saved_fail["result"]["reason"], rendered)

        # 2) A task with one successful write still ends as 'completed' (even if an earlier step failed)
        task_queue.add("Recover with write", cfg=self.cfg)
        c_ok = task_queue.next(cfg=self.cfg)
        ok_brain = mock.MagicMock()
        ok_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "data/missing_input.txt", "why": "Optional read"},
                    {"action": "write_file", "path": "data/drafts/recovered.md", "content": "written ok", "why": "Save output"},
                ]
            },
        )
        res_ok = task_runner.run_task(c_ok, self.cfg, brain=ok_brain)
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["status"], "completed")
        self.assertEqual((self.tmp / "data" / "drafts" / "recovered.md").read_text(encoding="utf-8"), "written ok")

    def test_jarvis_status_output_and_cli_script(self) -> None:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        task_queue.add("Queued today", cfg=self.cfg)
        c_done = task_queue.add("Done today", cfg=self.cfg)
        task_queue.complete(task_queue.next(cfg=self.cfg)["id"], {"ok": True}, cfg=self.cfg)
        c_fail = task_queue.add("Fail today", cfg=self.cfg)
        task_queue.fail(task_queue.next(cfg=self.cfg)["id"], {"reason": "oops"}, cfg=self.cfg)

        all_phase_tests = {t: True for spec in project_status._PHASE_SPECS for t in spec["tests"]}

        # Normal status call must never hit the network / Gemini API
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("normal status must not call network")):
            st = project_status.collect_project_status(
                self.cfg,
                test_count_override=25,
                test_results_override=all_phase_tests,
                meminfo_override={"total_mb": 14458, "free_mb": 400, "available_mb": 3500},
                today_str=today_str,
            )
        self.assertGreater(st["weighted_completion_pct"], 0)
        self.assertTrue(st["tests_verified"])
        self.assertEqual(st["test_count"], 25)
        self.assertEqual(st["tasks_today"]["queued"], 1)
        self.assertEqual(st["tasks_today"]["completed"], 1)
        self.assertEqual(st["tasks_today"]["failed"], 1)
        self.assertFalse(st["jarvisd"]["running"])

        text = project_status.format_project_status(st)
        self.assertIn("TEST-VERIFIED CHECKLIST", text)
        self.assertIn("[done]", text)
        self.assertIn("[partial]", text)
        self.assertIn("Clip Batching, Captions & Campaign Outreach", text)

        # Failing tests drop phase earned percentage to 0% even when all source files exist.
        broken_tests = dict(all_phase_tests)
        for t in project_status._PHASE_SPECS[-1]["tests"]:
            broken_tests[t] = False
        broken_st = project_status.collect_project_status(
            self.cfg,
            test_count_override=25,
            test_results_override=broken_tests,
            today_str=today_str,
        )
        self.assertEqual(broken_st["phases"][-1]["status"], "failing")
        self.assertEqual(broken_st["phases"][-1]["earned"], 0)

        # Without running tests, label explicitly reports unverified file checklist with 0% progress.
        unverified_st = project_status.collect_project_status(
            self.cfg,
            skip_tests=True,
            test_count_override=0,
            today_str=today_str,
        )
        self.assertFalse(unverified_st["tests_verified"])
        self.assertEqual(unverified_st["weighted_completion_pct"], 0)
        self.assertIn("FILE CHECKLIST ONLY", project_status.format_project_status(unverified_st))

        empty_root = self.tmp / "empty_code_root"
        empty_root.mkdir(parents=True, exist_ok=True)
        empty_st = project_status.collect_project_status(
            self.cfg,
            code_root=empty_root,
            test_results_override=all_phase_tests,
            test_count_override=0,
            today_str=today_str,
        )
        self.assertIn("[not started]", project_status.format_project_status(empty_st))
        self.assertIn("Tests: 25", text)
        self.assertIn("jarvisd: stopped", text)
        self.assertIn("Disk free:", text)
        self.assertIn("RAM free:", text)
        self.assertIn("queued=1, completed=1, failed=1", text)

        status_sh = Path(__file__).resolve().parents[1] / "jarvis-status"
        self.assertTrue(status_sh.is_file())
        if os.name != "nt":
            syn = subprocess.run(["bash", "-n", str(status_sh)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, syn.stderr)
        _ = c_done, c_fail

    def test_runner_build_context_missing_read_preflight_and_existing_read(self) -> None:
        # Three: build_context() expands ~ to real home, lists entries without contents, and caps at 60 lines with [truncated]
        fake_home = self.tmp / "ctx_home"
        fake_jarvis = fake_home / "jarvis"
        (fake_jarvis / "data" / "drafts").mkdir(parents=True)
        (fake_jarvis / "drafts").mkdir(parents=True)
        (fake_jarvis / "data" / "queue.json").write_text('{"secret_content_not_shown": true}', encoding="utf-8")
        (fake_jarvis / "drafts" / "clip_a.mp4").write_bytes(b"mp4")
        (fake_jarvis / "data" / "drafts" / "note_a.md").write_text("do not leak contents", encoding="utf-8")

        with mock.patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home)}, clear=False):
            ctx_no_cfg = task_runner.build_context()
        self.assertIn(str(fake_jarvis.resolve()), ctx_no_cfg)
        self.assertIn("queue.json", ctx_no_cfg)
        self.assertIn("clip_a.mp4", ctx_no_cfg)
        self.assertIn("note_a.md", ctx_no_cfg)
        self.assertNotIn("~", ctx_no_cfg)
        self.assertNotIn("secret_content_not_shown", ctx_no_cfg)
        self.assertNotIn("do not leak contents", ctx_no_cfg)

        # Verify >60 entries truncates strictly to <=60 lines ending with "[truncated]"
        for i in range(70):
            (fake_jarvis / "drafts" / f"extra_{i:02d}.mp4").write_bytes(b"x")
        with mock.patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home)}, clear=False):
            ctx_capped = task_runner.build_context()
        cap_lines = ctx_capped.splitlines()
        self.assertEqual(len(cap_lines), 60)
        self.assertEqual(cap_lines[-1], "[truncated]")

        # Verify plan_task_steps injects CONTEXT heading and rule into Brain prompt
        home_cfg = _temp_cfg(fake_jarvis)
        prompt_brain = mock.MagicMock()
        prompt_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={"steps": [{"action": "read_file", "path": "data/queue.json", "why": "ok"}]},
        )
        task_runner.plan_task_steps({"id": "t_ctx", "goal": "check queue"}, home_cfg, brain=prompt_brain)
        sys_p, usr_p = prompt_brain.ask_json.call_args.args[:2]
        self.assertIn("only use file paths that appear in CONTEXT", sys_p)
        self.assertIn("CONTEXT\n", usr_p)
        self.assertIn("queue.json", usr_p)

        # One: plan referencing missing path skips read_file and fails cleanly with "planned paths do not exist"
        task_queue.add("Invented readme task", cfg=home_cfg)
        c_missing = task_queue.next(cfg=home_cfg)
        missing_brain = mock.MagicMock()
        missing_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "data/drafts/README.txt", "why": "Hallucinated path"}
                ]
            },
        )
        res_missing = task_runner.run_task(c_missing, home_cfg, brain=missing_brain)
        self.assertFalse(res_missing["ok"])
        self.assertEqual(res_missing["status"], "failed")
        self.assertEqual(res_missing["reason"], "planned paths do not exist")
        self.assertTrue(res_missing["results"][0]["skipped"])
        self.assertEqual(res_missing["results"][0]["reason"], "path not in context / does not exist")

        # Two: plan reading a path that DOES exist still succeeds cleanly
        task_queue.add("Read real draft note", cfg=home_cfg)
        c_real = task_queue.next(cfg=home_cfg)
        real_brain = mock.MagicMock()
        real_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test-model",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "data/drafts/note_a.md", "why": "Read real file"}
                ]
            },
        )
        res_real = task_runner.run_task(c_real, home_cfg, brain=real_brain)
        self.assertTrue(res_real["ok"])
        self.assertEqual(res_real["status"], "completed")
        self.assertEqual(res_real["steps_executed"], 1)
        self.assertIn("do not leak contents", res_real["results"][0]["preview"])

    def test_jarvis_status_live_smoke_check_without_network(self) -> None:
        class _FakeResp:
            def __init__(self, payload: dict):
                self._body = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        long_reply = "LIVE_OK " + ("A" * 120)

        def fake_urlopen(req, timeout=30):
            self.assertIn("models/gemini-3.5-flash:generateContent", req.full_url)
            return _FakeResp({"candidates": [{"content": {"parts": [{"text": long_reply}]}}]})

        stdout_buf = io.StringIO()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza_live_mock"}, clear=True):
            with mock.patch("jarvis.project_status.load_config", return_value=self.cfg):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    with contextlib.redirect_stdout(stdout_buf):
                        rc = project_status.main(["--live"])
        self.assertEqual(rc, 0)
        rendered = stdout_buf.getvalue()
        self.assertIn("Provider: gemini", rendered)
        self.assertIn("Model: gemini-3.5-flash", rendered)
        self.assertIn("Latency:", rendered)
        self.assertIn(" ms", rendered)
        reply_line = [ln for ln in rendered.splitlines() if ln.startswith("Reply: ")][0]
        self.assertEqual(len(reply_line[len("Reply: ") :]), 80)

        # Normal main() never touches urlopen or live check
        with mock.patch("jarvis.project_status.load_config", return_value=self.cfg):
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not hit network")):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_normal = project_status.main([])
        self.assertEqual(rc_normal, 0)

        # Failure exits non-zero with a clear message
        fail_buf = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("jarvis.project_status.load_config", return_value=self.cfg):
                with contextlib.redirect_stdout(fail_buf):
                    rc_fail = project_status.main(["--live"])
        self.assertNotEqual(rc_fail, 0)
        self.assertIn("LIVE CHECK FAILED", fail_buf.getvalue())
        self.assertIn("GEMINI_API_KEY", fail_buf.getvalue())

    def test_runner_listing_never_plans_read_file_and_skipped_step_continues(self) -> None:
        (self.tmp / "drafts").mkdir(parents=True, exist_ok=True)
        (self.tmp / "drafts" / "clip_01.mp4").write_bytes(b"mp4")
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs" / "brain.log").write_text("ok\n", encoding="utf-8")

        # 1) Planner prompt enforces listing rule and goal like "list the clips in drafts" never plans read_file
        misbehaving_brain = mock.MagicMock()
        misbehaving_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="gemini-3.5-flash",
            provider="gemini",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "logs/operations.log", "why": "Hallucinated file"},
                    {"action": "read_file", "path": "drafts/index.txt", "why": "Invented file"},
                ]
            },
        )
        steps, source = task_runner.plan_task_steps(
            {"id": "t_list", "goal": "list the clips in drafts"},
            self.cfg,
            brain=misbehaving_brain,
        )
        sys_prompt = misbehaving_brain.ask_json.call_args.args[0]
        self.assertIn("step 1 MUST be a read-only shell listing", sys_prompt)
        self.assertFalse(any(s.get("action") == "read_file" for s in steps))
        self.assertEqual(steps[0]["action"], "shell")
        self.assertIn("drafts", steps[0]["command"])
        self.assertEqual(source, "gemini:gemini-3.5-flash")

        # Offline fallback on folder listing also plans shell listing without read_file or bogus write
        offline_brain = mock.MagicMock()
        offline_brain.ask_json.return_value = mock.MagicMock(ok=False, model=None, parsed_json=None)
        off_steps, off_src = task_runner.plan_task_steps(
            {"id": "t_show_logs", "goal": "show what is in logs"},
            self.cfg,
            brain=offline_brain,
        )
        self.assertEqual(off_src, "offline_fallback")
        self.assertFalse(any(s.get("action") == "read_file" for s in off_steps))
        self.assertEqual(off_steps[0]["action"], "shell")
        self.assertIn("logs", off_steps[0]["command"])

        # 2) Skipped read_file step continues remaining steps and completes with skipped path named in result
        task_queue.add("Analyze logs/operations.log and inspect logs folder", cfg=self.cfg)
        c_partial = task_queue.next(cfg=self.cfg)
        partial_brain = mock.MagicMock()
        partial_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="gemini-3.5-flash",
            provider="gemini",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "logs/operations.log", "why": "Check operations log"},
                    {"action": "shell", "command": "ls -la logs", "why": "Inspect logs folder"},
                ]
            },
        )
        res_partial = task_runner.run_task(c_partial, self.cfg, brain=partial_brain)
        self.assertTrue(res_partial["ok"])
        self.assertEqual(res_partial["status"], "completed")
        self.assertIn("logs/operations.log", res_partial["skipped_paths"])
        self.assertIn("logs/operations.log", res_partial["note"])
        self.assertIn("brain.log", res_partial["results"][1]["stdout"])
        rep_txt = task_report.format_report(task_report.generate_report(self.cfg))
        self.assertIn("logs/operations.log", rep_txt)

        # 3) Skipped read_file + failing shell (no output produced anywhere) still fails cleanly
        task_queue.add("Missing log and failing shell", cfg=self.cfg)
        c_no_out = task_queue.next(cfg=self.cfg)
        no_out_brain = mock.MagicMock()
        no_out_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="gemini-3.5-flash",
            provider="gemini",
            parsed_json={
                "steps": [
                    {"action": "read_file", "path": "logs/operations.log", "why": "Missing file"},
                    {"action": "shell", "command": "ls missing_logs_dir", "why": "Missing dir"},
                ]
            },
        )
        res_no_out = task_runner.run_task(c_no_out, self.cfg, brain=no_out_brain)
        self.assertFalse(res_no_out["ok"])
        self.assertEqual(res_no_out["status"], "failed")
        self.assertNotEqual(res_no_out["reason"], "planned paths do not exist")

    def test_runner_deterministic_listing_handler_and_filesystem_resolution(self) -> None:
        # Layout mirrors ~/jarvis where drafts exists ONLY under ~/jarvis/data/drafts (depth 2)
        (self.tmp / "data" / "drafts").mkdir(parents=True, exist_ok=True)
        (self.tmp / "data" / "drafts" / "clip_alpha.mp4").write_bytes(b"mp4")
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs" / "runner.log").write_text("entry\n", encoding="utf-8")

        # 1) "list the clips in drafts" resolves to data/drafts, runs ls without EVER calling model/planner
        task_queue.add("list the clips in drafts", cfg=self.cfg)
        claimed_drafts = task_queue.next(cfg=self.cfg)
        never_call_brain = mock.MagicMock()
        never_call_brain.ask_json.side_effect = AssertionError("model must not be called for listing goals")

        with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
            res_drafts = task_runner.run_task(claimed_drafts, self.cfg, brain=never_call_brain)

        never_call_brain.ask_json.assert_not_called()
        self.assertTrue(res_drafts["ok"])
        self.assertEqual(res_drafts["status"], "completed")
        self.assertEqual(res_drafts["source"], "deterministic:listing")
        self.assertEqual(res_drafts["resolved_folder"], "data/drafts")
        self.assertEqual(Path(res_drafts["resolved_path"]).resolve(), (self.tmp / "data" / "drafts").resolve())
        self.assertIn("clip_alpha.mp4", res_drafts["output"])
        self.assertEqual(len(res_drafts["results"]), 1)
        self.assertEqual(res_drafts["results"][0]["action"], "shell")
        self.assertFalse(any(r.get("action") in ("read_file", "write_file") for r in res_drafts["results"]))

        # Case-insensitive folder word with "what's in" and "count" also skips the model cleanly
        for goal_txt in ("What's in DRAFTS?", "count files in Logs", "display data"):
            task_queue.add(goal_txt, cfg=self.cfg)
            claimed_var = task_queue.next(cfg=self.cfg)
            with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
                res_var = task_runner.run_task(claimed_var, self.cfg, brain=never_call_brain)
            self.assertTrue(res_var["ok"], goal_txt)
            self.assertEqual(res_var["status"], "completed", goal_txt)

        # 2) Folder word matching TWO real directories fails clearly with BOTH candidates named (never guesses)
        (self.tmp / "drafts").mkdir(parents=True, exist_ok=True)
        task_queue.add("list the clips in drafts", cfg=self.cfg)
        claimed_ambig = task_queue.next(cfg=self.cfg)
        with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
            res_ambig = task_runner.run_task(claimed_ambig, self.cfg, brain=never_call_brain)
        self.assertFalse(res_ambig["ok"])
        self.assertEqual(res_ambig["status"], "failed")
        self.assertIn("drafts", res_ambig["reason"])
        self.assertIn("data/drafts", res_ambig["reason"])
        self.assertEqual(sorted(res_ambig["candidates"]), ["data/drafts", "drafts"])

        # 3) Folder word matching ZERO real directories fails clearly naming real candidates
        task_queue.add("show what is in bogusdir", cfg=self.cfg)
        claimed_zero = task_queue.next(cfg=self.cfg)
        with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
            res_zero = task_runner.run_task(claimed_zero, self.cfg, brain=never_call_brain)
        self.assertFalse(res_zero["ok"])
        self.assertEqual(res_zero["status"], "failed")
        self.assertIn("bogusdir", res_zero["reason"])
        self.assertIn("data/drafts", res_zero["reason"])
        self.assertIn("logs", res_zero["reason"])

        # 4) Verify real ~/jarvis repository resolves "drafts" to ~/jarvis/data/drafts when clips_root is empty
        real_home = Path(__file__).resolve().parents[1]
        real_res = task_runner.resolve_listing_folder(
            "list the clips in drafts",
            {"paths": {"jarvis_home": str(real_home), "clips_root": str(self.tmp / "empty_clips_root")}},
        )
        self.assertIsNotNone(real_res)
        assert real_res is not None
        self.assertTrue(real_res["ok"], real_res.get("error"))
        self.assertEqual(real_res["matched_rel"], "data/drafts")
        self.assertEqual(Path(real_res["matched_path"]).resolve(), (real_home / "data" / "drafts").resolve())

    def test_runner_listing_drafts_resolves_to_clips_root_when_clips_mentioned(self) -> None:
        # Verify default config key `clips_root` expands ~/jarvis-clips cleanly
        default_cfg = load_config()
        self.assertIn("clips_root", default_cfg["paths"])
        self.assertEqual(
            default_cfg["_resolved_paths"]["clips_root"],
            Path(os.path.expanduser("~/jarvis-clips")).resolve(),
        )

        repo_dir = self.tmp / "jarvis"
        clips_dir = self.tmp / "jarvis-clips"
        (repo_dir / "data" / "drafts").mkdir(parents=True, exist_ok=True)
        (repo_dir / "data" / "drafts" / "20261203_note.md").write_text("markdown note", encoding="utf-8")
        (clips_dir / "drafts").mkdir(parents=True, exist_ok=True)
        (clips_dir / "drafts" / "real_clip_01.mp4").write_bytes(b"mp4")

        both_cfg = _temp_cfg(repo_dir)
        both_cfg["paths"]["clips_root"] = str(clips_dir)
        both_cfg["_resolved_paths"]["clips_root"] = clips_dir

        task_queue.add("list the clips in drafts", cfg=both_cfg)
        claimed = task_queue.next(cfg=both_cfg)
        never_brain = mock.MagicMock()
        never_brain.ask_json.side_effect = AssertionError("model must not be called for listing goals")

        with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
            res = task_runner.run_task(claimed, both_cfg, brain=never_brain)

        never_brain.ask_json.assert_not_called()
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["source"], "deterministic:listing")
        self.assertEqual(res["resolved_root"], "clips_root")
        self.assertEqual(res["resolved_folder"], "jarvis-clips/drafts")
        self.assertEqual(Path(res["resolved_path"]).resolve(), (clips_dir / "drafts").resolve())
        self.assertIn("real_clip_01.mp4", res["output"])
        self.assertNotIn("20261203_note.md", res["output"])

    def test_runner_listing_multi_root_conflict_refuses_and_names_all_candidates(self) -> None:
        repo_dir = self.tmp / "jarvis"
        clips_dir = self.tmp / "jarvis-clips"
        (repo_dir / "data" / "drafts").mkdir(parents=True, exist_ok=True)
        (repo_dir / "inbox").mkdir(parents=True, exist_ok=True)
        (clips_dir / "drafts").mkdir(parents=True, exist_ok=True)
        (clips_dir / "inbox").mkdir(parents=True, exist_ok=True)

        both_cfg = _temp_cfg(repo_dir)
        both_cfg["paths"]["clips_root"] = str(clips_dir)
        both_cfg["_resolved_paths"]["clips_root"] = clips_dir

        never_brain = mock.MagicMock()
        never_brain.ask_json.side_effect = AssertionError("model must not be called for ambiguous listing")

        for goal, expected_a, expected_b in [
            ("list drafts", repo_dir / "data" / "drafts", clips_dir / "drafts"),
            ("show what is in inbox", repo_dir / "inbox", clips_dir / "inbox"),
        ]:
            task_queue.add(goal, cfg=both_cfg)
            claimed = task_queue.next(cfg=both_cfg)
            with mock.patch("jarvis.runner.plan_task_steps", side_effect=AssertionError("planner must not be called")):
                res = task_runner.run_task(claimed, both_cfg, brain=never_brain)

            self.assertFalse(res["ok"], goal)
            self.assertEqual(res["status"], "failed", goal)
            self.assertEqual(res["source"], "deterministic:listing", goal)
            self.assertIn(str(expected_a.resolve()), res["reason"], goal)
            self.assertIn(str(expected_b.resolve()), res["reason"], goal)
            self.assertEqual(sorted(res["candidates"]), sorted([str(expected_a.resolve()), str(expected_b.resolve())]))

    def test_daemon_self_reload_smoke_and_failure_logging(self) -> None:
        pkg = self.tmp / "jarvis"
        pkg.mkdir(parents=True, exist_ok=True)
        init_py = pkg / "__init__.py"
        init_py.write_text("", encoding="utf-8")

        def bump_broken(_cfg):
            init_py.write_text("def broken(:\n", encoding="utf-8")
            os.utime(init_py, (time.time() + 10, time.time() + 10))
            return {"ok": True}

        import time
        err_buf = io.StringIO()
        with mock.patch("jarvis.runner.run_once", side_effect=bump_broken):
            with mock.patch("os.execv", side_effect=AssertionError("must not execv on failed import")):
                with contextlib.redirect_stderr(err_buf):
                    rc = task_runner.run_loop(self.cfg, poll_interval=0.01, max_iterations=1, print_startup_report=False)
        self.assertEqual(rc, 0)
        self.assertTrue((self.tmp / "logs" / "runner").is_dir())
        self.assertIn("SyntaxError", err_buf.getvalue())

        def bump_valid(_cfg):
            init_py.write_text("OK = True\n", encoding="utf-8")
            os.utime(init_py, (time.time() + 20, time.time() + 20))
            return {"ok": True}

        orig_cwd = os.getcwd()
        try:
            with mock.patch("jarvis.runner.run_once", side_effect=bump_valid):
                with mock.patch("os.execv", side_effect=SystemExit(99)) as exec_mock:
                    with self.assertRaises(SystemExit) as ctx:
                        task_runner.run_loop(self.cfg, poll_interval=0.01, max_iterations=1, print_startup_report=False)
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(ctx.exception.code, 99)
        self.assertIn("jarvis.runner", exec_mock.call_args.args[1])


if __name__ == "__main__":
    unittest.main()

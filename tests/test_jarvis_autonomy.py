"""Tests for autonomous queue, runner safety boundaries, daemon script, and report."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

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
        syn = subprocess.run(["bash", "-n", str(report_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

    def test_runner_path_expansion_containment_and_outside_refusal(self) -> None:
        fake_home = self.tmp / "fake_home"
        fake_jarvis = fake_home / "jarvis"
        (fake_jarvis / "drafts").mkdir(parents=True)
        (fake_jarvis / "drafts" / "clip1.mp4").write_bytes(b"mp4")
        (fake_home / "outside.txt").write_text("do not read", encoding="utf-8")

        home_cfg = _temp_cfg(fake_jarvis)
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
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

        st = project_status.collect_project_status(
            self.cfg,
            test_count_override=25,
            meminfo_override={"total_mb": 14458, "free_mb": 400, "available_mb": 3500},
            today_str=today_str,
        )
        self.assertGreater(st["weighted_completion_pct"], 0)
        self.assertEqual(st["test_count"], 25)
        self.assertEqual(st["tasks_today"]["queued"], 1)
        self.assertEqual(st["tasks_today"]["completed"], 1)
        self.assertEqual(st["tasks_today"]["failed"], 1)
        self.assertFalse(st["jarvisd"]["running"])

        text = project_status.format_project_status(st)
        self.assertIn("Phases:", text)
        self.assertIn("[done]", text)
        self.assertIn("[partial]", text)
        self.assertIn("[not started]", text)
        self.assertIn("Tests: 25", text)
        self.assertIn("jarvisd: stopped", text)
        self.assertIn("Disk free:", text)
        self.assertIn("RAM free:", text)
        self.assertIn("queued=1, completed=1, failed=1", text)

        status_sh = Path(__file__).resolve().parents[1] / "jarvis-status"
        self.assertTrue(status_sh.is_file())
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

        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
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
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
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


if __name__ == "__main__":
    unittest.main()

"""Tests for sleep/restart resilience, compact status, posting tracker, and weekly summary."""
from __future__ import annotations

import copy
import ctypes
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from jarvis import clip_batch, diagnostics, posts, queue as task_queue, resilience, runner as task_runner, safety, scheduler, status
from jarvis.clipper import VideoInfo
from jarvis.config import load_config


def _make_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "clips_done": base_dir / "done",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "env_file": base_dir / "config" / ".env",
        "stop_file": base_dir / "STOP",
    }
    cfg["clips"]["min_clip_seconds"] = 1
    cfg["clips"]["default_clip_seconds"] = 2
    cfg["clips"]["max_clip_seconds"] = 5
    return cfg


def _write_temp_config(cfg: dict, dest: Path) -> Path:
    isolated = copy.deepcopy(cfg)
    isolated.pop("_resolved_paths", None)
    isolated.pop("_config_path", None)
    dest.write_text(json.dumps(isolated, indent=2, default=str), encoding="utf-8")
    return dest


class ResilienceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_resilience_test_"))
        self.cfg = _make_cfg(self.tmp)
        for key in ("clips_inbox", "clips_drafts", "clips_done", "logs_dir", "data_dir"):
            self.cfg["_resolved_paths"][key].mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_resilience_audit_doc_has_five_lines(self) -> None:
        audit_path = Path(__file__).resolve().parents[1] / "docs" / "resilience_audit.md"
        self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
        lines = [line for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 5, f"Expected 5 lines in {audit_path}, got {len(lines)}: {lines}")

    def test_queue_recovery_and_idempotency(self) -> None:
        t_done = task_queue.add("Already done", cfg=self.cfg)
        task_queue.complete(task_queue.next(cfg=self.cfg)["id"], {"ok": True}, cfg=self.cfg)

        t_stuck = task_queue.add("Interrupted task", cfg=self.cfg)
        running_stuck = task_queue.next(cfg=self.cfg)
        self.assertEqual(running_stuck["id"], t_stuck["id"])

        t_exhausted = task_queue.add("Maxed out task", cfg=self.cfg)
        running_maxed = task_queue.next(cfg=self.cfg)
        for _ in range(2):
            task_queue.increment_attempt(running_maxed["id"], cfg=self.cfg)

        # First recovery with mocked dead worker PID transitions stuck->queued and maxed->failed.
        t0 = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        rec1 = resilience.recover_unfinished_work(
            self.cfg,
            now_dt=t0,
            pid_checker=lambda _pid: False,
            run_queued=False,
        )
        self.assertTrue(rec1["changed"])
        self.assertEqual(rec1["requeued_tasks"], [t_stuck["id"]])
        self.assertEqual(rec1["failed_tasks"], [t_exhausted["id"]])

        # Completed task must remain untouched.
        all_tasks = {t["id"]: t for t in task_queue.list(cfg=self.cfg)}
        self.assertEqual(all_tasks[t_done["id"]]["status"], "completed")
        self.assertEqual(all_tasks[t_stuck["id"]]["status"], "queued")
        self.assertEqual(all_tasks[t_exhausted["id"]]["status"], "failed")

        # Alive worker check does NOT prematurely requeue a queued or live task.
        live = task_queue.next(cfg=self.cfg)
        self.assertEqual(live["id"], t_stuck["id"])
        rec_live = resilience.recover_unfinished_work(
            self.cfg,
            now_dt=t0 + timedelta(seconds=10),
            pid_checker=lambda pid: pid == os.getpid(),
            run_queued=False,
        )
        self.assertFalse(rec_live["changed"])
        self.assertEqual(rec_live["requeued_tasks"], [])

        # Kill the worker PID -> requeue, then run a second time: completely idempotent.
        rec2 = resilience.recover_unfinished_work(
            self.cfg,
            now_dt=t0 + timedelta(seconds=20),
            pid_checker=lambda _pid: False,
            run_queued=False,
        )
        self.assertTrue(rec2["changed"])
        rec3 = resilience.recover_unfinished_work(
            self.cfg,
            now_dt=t0 + timedelta(seconds=25),
            pid_checker=lambda _pid: False,
            run_queued=False,
        )
        self.assertFalse(rec3["changed"])
        self.assertEqual(rec3["requeued_tasks"], [])
        self.assertEqual(rec3["failed_tasks"], [])
        self.assertFalse(rec3["batch_resumed"])

    def test_sleep_wake_gap_detection_and_scheduler_catchup(self) -> None:
        t0 = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        g0 = resilience.detect_time_gap(self.cfg, now_dt=t0, gap_threshold_s=120.0)
        self.assertFalse(g0["time_passed"])

        g1 = resilience.detect_time_gap(self.cfg, now_dt=t0 + timedelta(seconds=30), gap_threshold_s=120.0)
        self.assertFalse(g1["time_passed"])

        g2 = resilience.detect_time_gap(self.cfg, now_dt=t0 + timedelta(minutes=20), gap_threshold_s=120.0)
        self.assertTrue(g2["time_passed"])
        self.assertGreaterEqual(g2["gap_seconds"], 1170.0)

        # Stuck job recovers when check_wake_and_recover sees a sleep gap.
        t_wake = task_queue.add("Recover on wake", cfg=self.cfg)
        task_queue.next(cfg=self.cfg)
        # First tick seeds heartbeat, short tick does not trigger wake recovery.
        wake_short = resilience.check_wake_and_recover(
            self.cfg,
            now_dt=t0 + timedelta(minutes=20, seconds=10),
            gap_threshold_s=120.0,
            pid_checker=lambda _pid: False,
        )
        self.assertFalse(wake_short["woke"])

        wake_long = resilience.check_wake_and_recover(
            self.cfg,
            now_dt=t0 + timedelta(minutes=35),
            gap_threshold_s=120.0,
            pid_checker=lambda _pid: False,
        )
        self.assertTrue(wake_long["woke"])
        self.assertEqual(wake_long["requeued_tasks"], [t_wake["id"]])

        # Scheduler multi-day catch-up vs first-run semantics.
        daily_job = {"name": "daily_digest", "time_of_day": "23:55", "enabled": True}
        self.assertFalse(scheduler.is_job_due(daily_job, None, datetime(2026, 12, 6, 12, 0)))
        self.assertTrue(
            scheduler.is_job_due(
                daily_job,
                {"last_run_local_date": "2026-12-03"},
                datetime(2026, 12, 6, 8, 0),
            )
        )
        self.assertFalse(
            scheduler.is_job_due(
                daily_job,
                {"last_run_local_date": "2026-12-06"},
                datetime(2026, 12, 6, 23, 59),
            )
        )

    def test_runner_resumes_from_checkpoint_without_redoing_finished_steps(self) -> None:
        t = task_queue.add("Two step resilient task", cfg=self.cfg)
        running = task_queue.next(cfg=self.cfg)

        brain = MagicMock()
        brain.ask_json.return_value = MagicMock(
            ok=True,
            model="mock-brain",
            parsed_json={
                "steps": [
                    {"action": "read_file", "target": "README.md", "why": "step 1"},
                    {"action": "list_dir", "target": ".", "why": "step 2"},
                ]
            },
        )

        executed_steps: list[str] = []

        def _interrupt_on_second(step, _task, _step_num, _cfg, **_kwargs):
            executed_steps.append(str(step.get("action")))
            if len(executed_steps) == 1:
                return {"action": "read_file", "target": "README.md", "ok": True}
            raise KeyboardInterrupt("Simulated Chromebook sleep during step 2")

        with patch.object(task_runner, "execute_runner_step", side_effect=_interrupt_on_second):
            with self.assertRaises(KeyboardInterrupt):
                task_runner.run_task(running, self.cfg, brain=brain)

        mid_state = [x for x in task_queue.list(cfg=self.cfg) if x["id"] == t["id"]][0]
        self.assertEqual(mid_state["status"], "running")
        self.assertEqual(len((mid_state.get("checkpoint") or {}).get("completed_steps") or []), 1)

        # Recover on startup/wake and resume execution: step 1 must NOT re-run or re-plan.
        rec = resilience.recover_unfinished_work(self.cfg, pid_checker=lambda _p: False, run_queued=False)
        self.assertEqual(rec["requeued_tasks"], [t["id"]])

        resumed_steps: list[str] = []

        def _finish_remaining(step, _task, _step_num, _cfg, **_kwargs):
            resumed_steps.append(str(step.get("action")))
            return {"action": str(step.get("action")), "target": str(step.get("target")), "ok": True}

        resumed_task = task_queue.next(cfg=self.cfg)
        brain_after = MagicMock()
        with patch.object(task_runner, "execute_runner_step", side_effect=_finish_remaining):
            res = task_runner.run_task(resumed_task, self.cfg, brain=brain_after)

        self.assertTrue(res["ok"])
        self.assertEqual(resumed_steps, ["list_dir"])
        brain_after.ask_json.assert_not_called()
        final_state = [x for x in task_queue.list(cfg=self.cfg) if x["id"] == t["id"]][0]
        self.assertEqual(final_state["status"], "completed")

    def test_clip_batch_persist_and_idempotent_resume(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]

        inbox.mkdir(parents=True, exist_ok=True)
        clip_a = inbox / "clip_a.mp4"
        clip_b = inbox / "clip_b.mp4"
        clip_a.write_bytes(b"fake-mp4-clip-a")
        clip_b.write_bytes(b"fake-mp4-clip-b")

        def _fake_probe(video_path: Path) -> VideoInfo:
            dur = 3.0 if "clip_a" in Path(video_path).name else 4.0
            return VideoInfo(duration=dur, has_video=True, has_audio=True, width=160, height=120)

        def _fake_cut(src: Path, dest: Path, _start: float, _end: float, _has_audio: bool, _cfg: dict, _log) -> Path:
            out = Path(dest)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"staged-mp4-cut")
            return out

        def _fake_transcribe(video_path: Path, cfg: dict, log, *, has_audio: bool, meta_out: dict):
            meta_out.update({"detected_language": "en", "language_probability": 0.99, "gate": "passed"})
            segs = [
                {
                    "start": 0.0,
                    "end": 1.5,
                    "text": "First window caption",
                    "words": [{"word": "First", "start": 0.0, "end": 0.4}, {"word": "window", "start": 0.5, "end": 1.0}],
                },
                {
                    "start": 1.6,
                    "end": 3.0,
                    "text": "Second window caption",
                    "words": [{"word": "Second", "start": 1.6, "end": 2.0}, {"word": "window", "start": 2.1, "end": 2.6}],
                },
            ]
            return segs, "mock-groq"

        def _fake_windows(_segments, duration, _cfg, _log, *, segment_selector=None):
            if duration < 3.5:
                return [{"start": 0.0, "end": 1.5, "text": "Only one window"}]
            return [
                {"start": 0.0, "end": 1.5, "text": "Window one"},
                {"start": 1.6, "end": 3.0, "text": "Window two"},
            ]

        first_render_calls: list[str] = []

        def _interrupt_mid_clip_b(stage_path: Path, win: dict, _cfg, _log):
            first_render_calls.append(f"{stage_path.name}:{win['start']}")
            if "clip_b" in stage_path.name and float(win["start"]) > 1.0:
                raise KeyboardInterrupt("Simulated sleep mid-clip_b window 2")
            return {"events": 1, "passed": True, "frame_check": {"passed": True}}

        ram_ok = {"total_mb": 14400, "free_mb": 3000, "available_mb": 4000}
        with (
            patch.object(clip_batch, "probe_video", side_effect=_fake_probe),
            patch.object(clip_batch, "cut_vertical_highlight", side_effect=_fake_cut),
            patch.object(clip_batch, "transcribe_video", side_effect=_fake_transcribe),
        ):
            with self.assertRaises(KeyboardInterrupt):
                clip_batch.run_clip_batch(
                    self.cfg,
                    segment_selector=_fake_windows,
                    caption_renderer=_interrupt_mid_clip_b,
                    ram_override=ram_ok,
                )

        # clip_a succeeded & moved to done; clip_b still in inbox; no partial clip_b in drafts!
        self.assertTrue((done / "clip_a.mp4").is_file())
        self.assertFalse((inbox / "clip_a.mp4").exists())
        self.assertTrue((inbox / "clip_b.mp4").is_file())
        self.assertEqual(len(list(drafts.glob("*clip_b*.mp4"))), 0)

        # Resume with call tracking: clip_a must not re-run, and clip_b window 1 must not re-render!
        transcribe_calls: list[str] = []
        render_calls_after: list[str] = []

        def _track_transcribe(video_path: Path, cfg: dict, log, *, has_audio: bool, meta_out: dict):
            transcribe_calls.append(video_path.name)
            return _fake_transcribe(video_path, cfg, log, has_audio=has_audio, meta_out=meta_out)

        def _finish_render(stage_path: Path, win: dict, _cfg, _log):
            render_calls_after.append(f"{stage_path.name}:{win['start']}")
            return {"events": 1, "passed": True, "frame_check": {"passed": True}}

        with (
            patch.object(clip_batch, "probe_video", side_effect=_fake_probe),
            patch.object(clip_batch, "cut_vertical_highlight", side_effect=_fake_cut),
            patch.object(clip_batch, "transcribe_video", side_effect=_track_transcribe),
        ):
            resumed = clip_batch.resume_clip_batch(
                self.cfg,
                pid_checker=lambda _p: False,
                segment_selector=_fake_windows,
                caption_renderer=_finish_render,
                ram_override=ram_ok,
            )
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(transcribe_calls, [])
        self.assertEqual(len(render_calls_after), 1)
        self.assertIn("1.6", render_calls_after[0])
        self.assertTrue((done / "clip_b.mp4").is_file())
        self.assertEqual(len(list(drafts.glob("*clip_b*.mp4"))), 2)

        # Calling resume_clip_batch again is a no-op (idempotent).
        second_resume = clip_batch.resume_clip_batch(self.cfg, pid_checker=lambda _p: False)
        self.assertEqual(second_resume, {"resumed": False, "reason": "no_unfinished_batch"})

    def test_status_cli_prints_under_ten_lines_and_reports_stuck_jobs(self) -> None:
        cfg_path = _write_temp_config(self.cfg, self.tmp / "config.json")
        queue_path = task_queue.resolve_queue_path(self.cfg)
        lock_path = queue_path.with_suffix(".queue.lock")
        state_path = resilience.resolve_resilience_state_path(self.cfg)
        try:
            t_q = task_queue.add("Queued test work", cfg=self.cfg)
            t_stuck = task_queue.add("Stuck worker task", cfg=self.cfg)
            # Move t_stuck to running with a dead PID
            running = task_queue.next(cfg=self.cfg)
            self.assertEqual(running["id"], t_q["id"])  # next pops oldest queued
            with patch.object(os, "getpid", return_value=999999):
                task_queue.next(cfg=self.cfg)  # t_stuck now running under dead pid 999999

            last_dt = datetime.now(timezone.utc) + timedelta(minutes=5)
            resilience.record_last_run(
                self.cfg,
                source="unit_test",
                now_dt=last_dt,
            )

            out_buf = io.StringIO()
            with patch("sys.stdout", out_buf):
                rc = status.main(["--config", str(cfg_path)])
            self.assertEqual(rc, 0)
            text = out_buf.getvalue().strip()
            lines = text.splitlines()
            self.assertLess(len(lines), 10, f"Status must be < 10 lines, got {len(lines)}:\n{text}")
            self.assertIn("Queue:", text)
            self.assertIn("Last run:", text)
            self.assertIn(last_dt.strftime("%Y-%m-%d"), text)
            self.assertIn("Stuck jobs", text)
            self.assertIn(t_stuck["id"], text)

            # Also test --recover clears dead PID task idempotently via subprocess
            env = os.environ.copy()
            env["JARVIS_CONFIG"] = str(cfg_path)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            proc = subprocess.run(
                [sys.executable, "-m", "jarvis.status", "--recover"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            sub_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            self.assertLess(len(sub_lines), 10)
            self.assertIn("Stuck jobs: none", proc.stdout)
        finally:
            lock_path.unlink(missing_ok=True)
            queue_path.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            cfg_path.unlink(missing_ok=True)

    def test_posts_tracker_cli_weekly_summary_and_disabled_scheduler_default(self) -> None:
        cfg_path = _write_temp_config(self.cfg, self.tmp / "config.json")
        env = os.environ.copy()
        env["JARVIS_CONFIG"] = str(cfg_path)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

        # 1) Add post via CLI, ensuring secret tokens are redacted in posts.json
        r1 = subprocess.run(
            [
                sys.executable,
                "-m",
                "jarvis.posts",
                "add",
                "/tmp/clip_best.mp4",
                "tiktok",
                "https://tiktok.com/@a/1?key=gsk_supersecret123456789",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        raw_posts = (self.cfg["_resolved_paths"]["data_dir"] / "posts.json").read_text(encoding="utf-8")
        self.assertNotIn("gsk_supersecret123456789", raw_posts)
        self.assertIn("[REDACTED]", raw_posts)

        # 2) Record multiple views snapshots over time via CLI + API
        r2 = subprocess.run(
            [sys.executable, "-m", "jarvis.posts", "views", "post_1", "150"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)

        posts.record_views(
            "1",
            1400,
            cfg=self.cfg,
            now_dt=datetime.now().astimezone() + timedelta(minutes=1),
        )
        posts.add_post("clip_second.mp4", "youtube", "shorts test", cfg=self.cfg)
        posts.record_views("post_2", 350, cfg=self.cfg)

        # Add an older post (14 days ago) with huge views; weekly_summary should exclude it.
        old_dt = datetime.now().astimezone() - timedelta(days=14)
        old_entry = posts.add_post("clip_old.mp4", "instagram", "old reel", cfg=self.cfg, now_dt=old_dt)
        posts.record_views(old_entry["id"], 9000, cfg=self.cfg, now_dt=old_dt + timedelta(hours=2))

        # 3) `list` prints one line per post with latest views, plus Total line
        r_list = subprocess.run(
            [sys.executable, "-m", "jarvis.posts", "list"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_list.returncode, 0, r_list.stderr)
        list_lines = [ln for ln in r_list.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(list_lines), 4, f"Expected 3 post lines + Total line, got:\n{r_list.stdout}")
        self.assertIn("views=1400", list_lines[0])
        self.assertIn("views=350", list_lines[1])
        self.assertIn("views=9000", list_lines[2])
        self.assertIn("Total: 3 posts, 10750 views", list_lines[3])

        # 4) Weekly summary prints posts this week, total views, and best clip
        r_weekly = subprocess.run(
            [sys.executable, "-m", "jarvis.posts", "--weekly"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_weekly.returncode, 0, r_weekly.stderr)
        self.assertIn("Posts this week: 2", r_weekly.stdout)
        self.assertIn("Total views: 1750", r_weekly.stdout)
        self.assertIn("clip_best.mp4", r_weekly.stdout)
        self.assertIn("1400 views", r_weekly.stdout)

        # 5) Real config.json includes weekly_posts_summary with enabled=false by default
        real_cfg = load_config()
        jobs = {j["name"]: j for j in (real_cfg.get("scheduler", {}).get("jobs") or [])}
        self.assertIn("weekly_posts_summary", jobs)
        self.assertIs(jobs["weekly_posts_summary"]["enabled"], False)

        # Scheduler ignores disabled job by default, and runs it when explicitly enabled
        ran_cmds: list[list[str]] = []
        test_logger = logging.getLogger("test_resilience_scheduler")

        def _fake_subproc(cmd, **_kwargs):
            ran_cmds.append(list(cmd))
            return MagicMock(returncode=0, stdout="ok", stderr="")

        with patch("jarvis.scheduler.subprocess.run", side_effect=_fake_subproc):
            ran_default = scheduler.run_due_jobs(self.cfg, test_logger)
        self.assertGreaterEqual(ran_default, 0)
        self.assertFalse(any("jarvis.posts" in " ".join(c) for c in ran_cmds))

        enabled_cfg = copy.deepcopy(self.cfg)
        for job in enabled_cfg["scheduler"]["jobs"]:
            if job["name"] == "weekly_posts_summary":
                job["enabled"] = True
            else:
                job["enabled"] = False
        ran_cmds.clear()
        with patch("jarvis.scheduler.subprocess.run", side_effect=_fake_subproc):
            ran_enabled = scheduler.run_due_jobs(enabled_cfg, test_logger)
        self.assertEqual(ran_enabled, 1)
        self.assertTrue(any("jarvis.posts" in " ".join(c) and "--weekly" in c for c in ran_cmds))

    def test_is_pid_alive_windows_never_calls_os_kill(self) -> None:
        # Real current process PID must always report alive on POSIX and Windows without killing pytest.
        self.assertTrue(safety.is_pid_alive(os.getpid()))
        self.assertFalse(safety.is_pid_alive(None))
        self.assertFalse(safety.is_pid_alive(0))
        self.assertFalse(safety.is_pid_alive(-42))
        self.assertFalse(safety.is_pid_alive(True))
        self.assertFalse(safety.is_pid_alive("not-a-pid"))

        # Guarded Windows emulation: OpenProcess + GetExitCodeProcess handle all cases, never os.kill(..., 0)
        closed_handles: list[int] = []
        state = {"handle": 0x123, "exit_ok": 1, "exit_code": 259, "last_error": 0}

        def _fake_open_process(_access: int, _inherit: bool, _pid: int) -> int:
            return int(state["handle"])

        def _fake_get_exit_code(_handle: int, exit_code_ptr) -> int:
            if hasattr(exit_code_ptr, "_obj"):
                exit_code_ptr._obj.value = int(state["exit_code"])
            return int(state["exit_ok"])

        def _fake_close_handle(handle: int) -> int:
            closed_handles.append(int(handle))
            return 1

        fake_kernel32 = SimpleNamespace(
            OpenProcess=_fake_open_process,
            GetExitCodeProcess=_fake_get_exit_code,
            CloseHandle=_fake_close_handle,
            GetLastError=lambda: int(state["last_error"]),
        )
        fake_windll = SimpleNamespace(kernel32=fake_kernel32)

        with (
            patch.object(safety.os, "name", "nt"),
            patch.object(ctypes, "windll", fake_windll, create=True),
            patch.object(os, "kill", side_effect=AssertionError("os.kill(..., 0) must never run on Windows")),
        ):
            # 1) STILL_ACTIVE (259) -> alive, handle closed, all wrapper callers delegate cleanly
            self.assertTrue(safety.is_pid_alive(4321))
            self.assertEqual(closed_handles, [0x123])
            self.assertTrue(task_queue._default_pid_alive(4321))
            self.assertTrue(resilience.is_pid_alive(4321))
            self.assertTrue(clip_batch._pid_is_alive(4321))

            # 2) Exited process exit code (0) -> not alive, handle still closed
            closed_handles.clear()
            state["exit_code"] = 0
            self.assertFalse(safety.is_pid_alive(4321))
            self.assertEqual(closed_handles, [0x123])

            # 3) OpenProcess failure with ERROR_ACCESS_DENIED (5) -> process exists
            state["handle"] = 0
            state["last_error"] = 5
            self.assertTrue(safety.is_pid_alive(4321))

            # 4) OpenProcess failure with ERROR_INVALID_PARAMETER (87) -> dead/nonexistent
            state["last_error"] = 87
            self.assertFalse(safety.is_pid_alive(4321))

            # 5) Daemon runtime check skips /proc and avoids os.kill on Windows
            pid_file = self.tmp / "data" / "jarvisd.pid"
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text("4321\n", encoding="utf-8")
            state["handle"] = 0x456
            state["exit_code"] = 259
            self.assertEqual(diagnostics._check_daemon_runtime(self.cfg), {"running": True, "pid": 4321})

            # 6) PID > DWORD max is safely rejected
            self.assertFalse(safety.is_pid_alive(0x1_0000_0000))

    def test_queue_lock_reentrant_and_windows_nonblocking_release(self) -> None:
        q_path = task_queue.resolve_queue_path(self.cfg)
        lock_path = q_path.with_suffix(".queue.lock")

        # Re-entering _queue_lock in the same thread must not self-deadlock, and must release handle cleanly.
        with task_queue._queue_lock(q_path):
            with task_queue._queue_lock(q_path):
                tasks = task_queue.list(cfg=self.cfg)
                self.assertEqual(tasks, [])
        lock_path.unlink(missing_ok=True)

        # Emulate Windows msvcrt locking and assert LK_NBLCK (never blocking LK_LOCK) + LK_UNLCK on unwind
        calls: list[tuple[int, int]] = []
        fail_always = {"busy": False}

        def _fake_locking(_fd: int, mode: int, nbytes: int) -> None:
            calls.append((mode, nbytes))
            if fail_always["busy"] and mode != 0:
                raise OSError("PermissionError: locked")

        fake_msvcrt = SimpleNamespace(LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=0, locking=_fake_locking)
        with (
            patch.object(task_queue, "fcntl", None),
            patch.object(task_queue, "msvcrt", fake_msvcrt),
            patch.object(task_queue, "_LOCK_RETRY_ATTEMPTS", 3),
            patch.object(task_queue, "_LOCK_RETRY_SLEEP_SECONDS", 0.0),
        ):
            with self.assertRaises(RuntimeError):
                with task_queue._queue_lock(q_path):
                    raise RuntimeError("boom inside lock")
            self.assertEqual(calls, [(2, 1), (0, 1)])

            calls.clear()
            fail_always["busy"] = True
            with self.assertRaises(TimeoutError):
                with task_queue._queue_lock(q_path):
                    pass
            self.assertEqual(calls, [(2, 1), (2, 1), (2, 1)])

        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

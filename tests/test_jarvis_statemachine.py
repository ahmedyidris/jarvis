from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from jarvis.statemachine import (
    DEFAULT_STEP_BUDGET,
    TaskStateMachine,
    call_tool_with_retry,
    run_task_from_db,
)


class StateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "tasks.db"
        self.sm = TaskStateMachine(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_states_and_single_line_journal_entries(self) -> None:
        task = self.sm.create_task("audit local health\nwith details", budget=20)
        self.assertEqual(task["state"], "queued")
        self.assertEqual(task["budget"], DEFAULT_STEP_BUDGET)

        self.sm.transition(task["id"], "planning", "start\nplanning")
        self.sm.transition(task["id"], "acting", "step 1", step=1)
        self.sm.transition(task["id"], "waiting_approval", "needs approval", step=1)
        self.sm.transition(task["id"], "acting", "approved", step=1)
        final = self.sm.transition(task["id"], "done", "completed", step=2)
        self.assertEqual(final["state"], "done")

        t_ab = self.sm.create_task("abandonable task")
        abandoned = self.sm.transition(t_ab["id"], "abandoned", "cancelled by operator")
        self.assertEqual(abandoned["state"], "abandoned")

        entries = self.sm.recent_journal(task["id"])
        self.assertEqual(len(entries), 6)
        for entry in entries:
            self.assertNotIn("\n", entry["reason"])
            self.assertTrue(entry["timestamp"])

    def test_restart_pickup_resumes_from_last_step(self) -> None:
        task = self.sm.create_task("multi-step restart job", budget=20)
        self.sm.transition(task["id"], "planning", "init")
        self.sm.transition(task["id"], "acting", "step 1", step=1)
        self.sm.transition(task["id"], "planning", "step 1 ok", step=1)
        self.sm.transition(task["id"], "acting", "step 2 interrupted", step=2)

        # Simulate jarvisd restart with a fresh TaskStateMachine handle on same DB
        restarted_sm = TaskStateMachine(self.db_path)
        picked = restarted_sm.next_resumable_or_queued()
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked["id"], task["id"])
        self.assertEqual(picked["step"], 2)

        seen_steps: list[int] = []

        def step_fn(cur: dict, next_step: int) -> dict:
            seen_steps.append(next_step)
            if next_step >= 4:
                return {"done": True, "reason": "finished after restart"}
            return {"reason": f"completed step {next_step}"}

        done_task = run_task_from_db(restarted_sm, task["id"], step_fn)
        self.assertEqual(seen_steps, [3, 4])
        self.assertEqual(done_task["state"], "done")
        self.assertEqual(done_task["step"], 4)

    def test_step_budget_20_and_wall_clock_limit_mark_failed(self) -> None:
        t_steps = self.sm.create_task("infinite loop task", budget=20)
        res_steps = run_task_from_db(self.sm, t_steps["id"], lambda cur, s: {"reason": f"step {s}"})
        self.assertEqual(res_steps["state"], "failed")
        self.assertEqual(res_steps["step"], 20)
        self.assertIn("step_budget_exceeded", res_steps["result"]["failure_reason"])

        t_wall = self.sm.create_task("slow wall clock task", budget=20)
        self.sm.transition(t_wall["id"], "planning", "manual pickup")
        self.sm.transition(
            t_wall["id"],
            "planning",
            "poison clock for wall-limit test",
            payload_patch={"_wall_start_mono": 1.0},
        )
        res_wall = run_task_from_db(
            self.sm,
            t_wall["id"],
            lambda cur, s: {"done": True},
            max_wall_clock_sec=0.01,
        )
        self.assertEqual(res_wall["state"], "failed")
        self.assertIn("wall_clock_limit_exceeded", res_wall["result"]["failure_reason"])

    def test_tool_retry_three_attempts_and_failure_marking(self) -> None:
        task = self.sm.create_task("flaky tool call")
        self.sm.transition(task["id"], "planning", "start")
        self.sm.transition(task["id"], "acting", "call tool")

        calls = {"count": 0}

        def always_fails() -> None:
            calls["count"] += 1
            raise RuntimeError(f"boom_{calls['count']}")

        ok, value, err = call_tool_with_retry(
            self.sm,
            task["id"],
            "probe_disk",
            always_fails,
            max_attempts=3,
            base_delay_sec=0.005,
        )
        self.assertFalse(ok)
        self.assertIsNone(value)
        self.assertEqual(calls["count"], 3)
        self.assertIn("tool_retries_exhausted", err or "")

        failed_task = self.sm.get_task(task["id"])
        assert failed_task is not None
        self.assertEqual(failed_task["state"], "failed")

        attempt_lines = [
            e for e in self.sm.recent_journal(task["id"])
            if "tool=probe_disk" in e["reason"] and "attempt=" in e["reason"]
        ]
        self.assertEqual(len(attempt_lines), 3)


if __name__ == "__main__":
    unittest.main()

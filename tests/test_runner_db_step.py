from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis.config import load_config
from jarvis.runner import run_db_task_cycle
from jarvis.statemachine import TaskStateMachine


class RunnerDbStepOptionATests(unittest.TestCase):
    def _make_cfg(self, tmp: Path) -> dict:
        cfg = copy.deepcopy(load_config())
        cfg["_resolved_paths"] = dict(cfg.get("_resolved_paths") or {})
        cfg["_resolved_paths"].update(
            {
                "jarvis_home": tmp,
                "clips_root": tmp / "clips",
                "clips_inbox": tmp / "clips" / "inbox",
                "clips_drafts": tmp / "clips" / "drafts",
                "clips_done": tmp / "clips" / "done",
                "data_dir": tmp / "data",
                "logs_dir": tmp / "logs",
                "memory_dir": tmp / "data" / "memory",
                "approvals_pending_dir": tmp / "approvals" / "pending",
                "approvals_approved_dir": tmp / "approvals" / "approved",
                "stop_file": tmp / "STOP",
                "env_file": tmp / ".env",
                "task_queue_file": tmp / "data" / "queue.json",
                "tasks_file": tmp / "data" / "tasks.json",
                "audit_file": tmp / "logs" / "actions.jsonl",
            }
        )
        for key in (
            "data_dir",
            "logs_dir",
            "memory_dir",
            "approvals_pending_dir",
            "approvals_approved_dir",
        ):
            cfg["_resolved_paths"][key].mkdir(parents=True, exist_ok=True)
        return cfg

    def test_empty_queue_returns_none(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_db_empty_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            db = tmp / "data" / "tasks.db"
            out = run_db_task_cycle(cfg, db_path=db)
            self.assertIsNone(out)

    def test_happy_path_plans_once_and_executes_steps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_db_happy_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            sm = TaskStateMachine(tmp / "data" / "tasks.db")
            row = sm.create_task("check health and approvals", reason="test_happy")

            fake_plan = {
                "source": "mock",
                "model": "mock",
                "summary": "two steps",
                "steps": [
                    {"tool": "get_system_health", "args": {}},
                    {"tool": "list_approvals", "args": {}},
                ],
            }
            fake_registry = object()
            with (
                mock.patch("jarvis.core.build_default_registry", return_value=fake_registry) as m_reg,
                mock.patch("jarvis.core.plan_goal", return_value=fake_plan) as m_plan,
                mock.patch(
                    "jarvis.core.execute_step",
                    side_effect=[
                        {"tool": "get_system_health", "status": "ok", "ok": True, "output": {"cpu": 1}},
                        {"tool": "list_approvals", "status": "ok", "ok": True, "output": {"pending": []}},
                    ],
                ) as m_exec,
            ):
                # Also verify default db_path=None resolves cfg[_resolved_paths][data_dir]/tasks.db.
                out = run_db_task_cycle(cfg)

            self.assertIsNotNone(out)
            self.assertEqual(out["state"], "done")
            self.assertGreaterEqual(m_reg.call_count, 1)
            self.assertEqual(m_plan.call_count, 1)
            plan_args, _ = m_plan.call_args
            self.assertEqual(plan_args[0], "check health and approvals")
            self.assertIs(plan_args[1], fake_registry)
            self.assertIs(plan_args[2], cfg)

            self.assertEqual(m_exec.call_count, 2)
            self.assertEqual(m_exec.call_args_list[0].args, (fake_plan["steps"][0], fake_registry, cfg))
            self.assertEqual(m_exec.call_args_list[1].args, (fake_plan["steps"][1], fake_registry, cfg))

            updated = sm.get_task(row["id"])
            assert updated is not None
            self.assertEqual(updated["state"], "done")
            self.assertEqual(updated["step"], 2)
            self.assertEqual(updated["payload"]["plan"], fake_plan["steps"])
            self.assertTrue(updated["result"]["step_1"]["ok"])
            self.assertTrue(updated["result"]["step_2"]["ok"])

    def test_failure_transitions_to_failed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_db_fail_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            db = tmp / "data" / "tasks.db"
            sm = TaskStateMachine(db)
            row = sm.create_task("broken goal", reason="test_fail")

            with (
                mock.patch("jarvis.core.build_default_registry", return_value=object()),
                mock.patch("jarvis.core.plan_goal", return_value={"steps": [{"tool": "boom", "args": {}}]}),
                mock.patch("jarvis.core.execute_step", side_effect=RuntimeError("boom")),
            ):
                out = run_db_task_cycle(cfg, db_path=db)

            self.assertIsNotNone(out)
            self.assertEqual(out["state"], "failed")
            self.assertEqual(sm.get_task(row["id"])["state"], "failed")

    def test_tool_ok_false_transitions_to_failed_and_pending_approval_waits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_db_outcomes_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            db = tmp / "data" / "tasks.db"
            sm = TaskStateMachine(db)
            fail_row = sm.create_task("unknown tool goal", reason="test_unknown")

            with (
                mock.patch("jarvis.core.build_default_registry", return_value=object()),
                mock.patch("jarvis.core.plan_goal", return_value={"steps": [{"tool": "unknown_tool", "args": {}}]}),
                mock.patch(
                    "jarvis.core.execute_step",
                    return_value={"tool": "unknown_tool", "status": "rejected_unknown_tool", "ok": False},
                ),
            ):
                fail_out = run_db_task_cycle(cfg, db_path=db)

            self.assertIsNotNone(fail_out)
            self.assertEqual(fail_out["state"], "failed")
            self.assertEqual(sm.get_task(fail_row["id"])["state"], "failed")

            wait_row = sm.create_task("publish update", reason="test_wait")
            with (
                mock.patch("jarvis.core.build_default_registry", return_value=object()),
                mock.patch("jarvis.core.plan_goal", return_value={"steps": [{"tool": "post_public", "args": {}}]}),
                mock.patch(
                    "jarvis.core.execute_step",
                    return_value={
                        "tool": "post_public",
                        "risk_level": "risky",
                        "status": "pending_approval",
                        "ok": False,
                        "pending_file": "approvals/pending/req.json",
                    },
                ),
            ):
                wait_out = run_db_task_cycle(cfg, db_path=db)

            self.assertIsNotNone(wait_out)
            self.assertEqual(wait_out["state"], "waiting_approval")
            self.assertEqual(sm.get_task(wait_row["id"])["state"], "waiting_approval")

    def test_retry_succeeds_after_transient_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_db_retry_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            db = tmp / "data" / "tasks.db"
            sm = TaskStateMachine(db)
            row = sm.create_task("flaky goal", reason="test_retry")

            with (
                mock.patch("jarvis.core.build_default_registry", return_value=object()),
                mock.patch("jarvis.core.plan_goal", return_value={"steps": [{"tool": "get_system_health", "args": {}}]}),
                mock.patch(
                    "jarvis.core.execute_step",
                    side_effect=[RuntimeError("temp_err"), {"ok": True, "status": "ok", "recovered": True}],
                ) as m_exec,
            ):
                out = run_db_task_cycle(cfg, db_path=db)

            self.assertIsNotNone(out)
            self.assertEqual(out["state"], "done")
            self.assertEqual(m_exec.call_count, 2)
            self.assertEqual(sm.get_task(row["id"])["state"], "done")

    def test_real_core_offline_plan_and_list_approvals_executes(self) -> None:
        from jarvis.brain import BrainResult
        from jarvis.runner import _run_task_cycle

        with tempfile.TemporaryDirectory(prefix="jarvis_db_real_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            sm = TaskStateMachine(tmp / "data" / "tasks.db")
            row = sm.create_task("list pending approvals", reason="test_real_core")

            offline = BrainResult(ok=False, offline=True, content="", model=None, error="offline_test")
            with (
                mock.patch("jarvis.brain.GroqBrain.ask_json", return_value=offline),
                mock.patch("jarvis.memory.MemoryStore.recall_as_context", return_value=""),
            ):
                out = _run_task_cycle(cfg)

            self.assertIsNotNone(out)
            self.assertEqual(out["state"], "done")
            updated = sm.get_task(row["id"])
            assert updated is not None
            self.assertEqual(updated["state"], "done")
            self.assertEqual(updated["payload"]["plan"][0]["tool"], "list_approvals")
            step1 = updated["result"]["step_1"]
            self.assertTrue(step1["ok"])
            self.assertEqual(step1["tool"], "list_approvals")
            self.assertEqual(step1["output"]["pending_count"], 0)


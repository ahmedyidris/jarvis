from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jarvis.statemachine import TaskStateMachine, call_tool_with_retry, run_task_from_db
VENV_PYTHON = REPO_ROOT.parent / "venv-ai" / "bin" / "python3"
PYTHON_BIN = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))


def _worker_main(db_path_str: str, out_path_str: str, max_steps: int) -> int:
    sm = TaskStateMachine(Path(db_path_str))
    task = sm.next_resumable_or_queued()
    if task is None:
        sys.stderr.write("worker: no resumable or queued task found\n")
        return 1

    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def step_fn(cur: dict, next_step: int) -> dict:
        if next_step > max_steps:
            return {"done": True, "reason": "all_steps_done"}
        marker = f"step_{next_step}"
        existing = out_path.read_text(encoding="utf-8").splitlines() if out_path.exists() else []
        if marker not in existing:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{marker}\n")
                fh.flush()
                os.fsync(fh.fileno())
        time.sleep(0.25)
        return {
            "done": next_step >= max_steps,
            "reason": f"completed_step_{next_step}",
        }

    final = run_task_from_db(sm, task["id"], step_fn)
    return 0 if final["state"] in ("done", "failed") else 2


class Kill9ResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.db_path = self.base / "tasks.db"
        self.out_path = self.base / "output.txt"
        self.sm = TaskStateMachine(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @unittest.skipUnless(hasattr(signal, "SIGKILL"), "SIGKILL not available on this platform")
    def test_sigkill_mid_task_resumes_without_duplicate_lines(self) -> None:
        task = self.sm.create_task("5-step sigkill durability test", budget=20)
        worker_script = str(Path(__file__).resolve())

        proc1 = subprocess.Popen(
            [PYTHON_BIN, worker_script, "--worker", str(self.db_path), str(self.out_path), "5"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        deadline = time.monotonic() + 15.0
        saw_step2 = False
        while time.monotonic() < deadline:
            if self.out_path.exists():
                lines = self.out_path.read_text(encoding="utf-8").splitlines()
                if "step_2" in lines:
                    saw_step2 = True
                    break
            if proc1.poll() is not None:
                _, err_out = proc1.communicate(timeout=2.0)
                self.fail(f"worker exited early with code {proc1.returncode}: {err_out}")
            time.sleep(0.02)

        if not saw_step2:
            os.kill(proc1.pid, signal.SIGKILL)
            _, err_out = proc1.communicate(timeout=5.0)
            partial = self.out_path.read_text(encoding="utf-8").splitlines() if self.out_path.exists() else []
            self.fail(f"child did not reach step_2 before timeout (lines={partial}, stderr={err_out})")

        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5.0)

        proc2 = subprocess.run(
            [PYTHON_BIN, worker_script, "--worker", str(self.db_path), str(self.out_path), "5"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15.0,
            check=True,
        )
        self.assertEqual(proc2.returncode, 0)

        lines = self.out_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, ["step_1", "step_2", "step_3", "step_4", "step_5"])
        self.assertEqual(len(lines), len(set(lines)))

        final_task = self.sm.get_task(task["id"])
        assert final_task is not None
        self.assertEqual(final_task["state"], "done")

        journal = self.sm.recent_journal(task["id"], limit=200)
        self.assertTrue(len(journal) >= 1, "expected journal entries after resume")
        resumed_entries = [
            e for e in journal
            if (
                str(e.get("step", "")) == "3"
                or "step_3" in str(e.get("reason", ""))
                or "completed_step_2" in str(e.get("reason", ""))
                or str(e.get("to_state", "")) == "done"
            )
        ]
        self.assertTrue(
            len(resumed_entries) >= 1,
            f"expected post-kill progress/completion in journal: {journal}",
        )

    def test_retry_succeeds_after_two_failures_and_fails_on_third(self) -> None:
        t_ok = self.sm.create_task("retry succeeds on 3rd attempt")
        self.sm.transition(t_ok["id"], "planning", "start")
        self.sm.transition(t_ok["id"], "acting", "run flaky tool")

        attempts_ok = {"n": 0}

        def flaky_ok() -> str:
            attempts_ok["n"] += 1
            if attempts_ok["n"] < 3:
                raise RuntimeError(f"transient_err_{attempts_ok['n']}")
            return "recovered_value"

        ok, val, err = call_tool_with_retry(
            self.sm,
            t_ok["id"],
            "flaky_ok",
            flaky_ok,
            max_attempts=3,
            base_delay_sec=0.005,
        )
        self.assertTrue(ok)
        self.assertEqual(val, "recovered_value")
        self.assertIsNone(err)
        self.assertEqual(attempts_ok["n"], 3)

        t_fail = self.sm.create_task("retry fails after 3 attempts")
        self.sm.transition(t_fail["id"], "planning", "start")
        self.sm.transition(t_fail["id"], "acting", "run broken tool")

        attempts_fail = {"n": 0}

        def flaky_fail() -> str:
            attempts_fail["n"] += 1
            raise RuntimeError(f"final_err_{attempts_fail['n']}")

        ok2, val2, err2 = call_tool_with_retry(
            self.sm,
            t_fail["id"],
            "flaky_fail",
            flaky_fail,
            max_attempts=3,
            base_delay_sec=0.005,
        )
        self.assertFalse(ok2)
        self.assertIsNone(val2)
        self.assertIn("final_err_3", err2 or "")
        self.assertEqual(attempts_fail["n"], 3)

        failed_task = self.sm.get_task(t_fail["id"])
        assert failed_task is not None
        self.assertEqual(failed_task["state"], "failed")
        self.assertIn("final_err_3", str(failed_task.get("result") or ""))


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        raise SystemExit(_worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    unittest.main()

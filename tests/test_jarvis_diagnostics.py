"""Offline unit tests for Stage 7 cross-platform diagnostics & dry-run cleaner."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from jarvis import diagnostics
from jarvis.config import load_config
from jarvis.safety import KillSwitchActiveError


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips_root",
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "clips_done": base_dir / "done",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


class DiagnosticsEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_diag_test_"))
        self.cfg = _temp_cfg(self.tmp)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_scan_system_schema_cross_platform_fallbacks_and_secret_redaction(self) -> None:
        report = diagnostics.scan_system(self.cfg)
        # Strictly JSON-serializable
        encoded = json.dumps(report)
        self.assertTrue(encoded)
        self.assertTrue(report["ok"])

        # OS / CPU / Memory / Disks / Processes / Sensors / Jarvis sections
        for key in ("os", "cpu", "memory", "disks", "top_processes", "sensors", "jarvis"):
            self.assertIn(key, report)
        self.assertIn("system", report["os"])
        self.assertIn("release", report["os"])
        self.assertIn("arch", report["os"])
        self.assertIn("cores", report["cpu"])
        self.assertIn("load_avg", report["cpu"])

        ram = report["memory"]["ram"]
        swap = report["memory"]["swap"]
        for field in ("total_mb", "available_mb", "used_mb", "used_pct"):
            self.assertIn(field, ram)
        for field in ("total_mb", "free_mb", "used_mb", "used_pct"):
            self.assertIn(field, swap)

        self.assertIsInstance(report["disks"], list)
        self.assertGreaterEqual(len(report["disks"]), 1)
        self.assertIn("mount", report["disks"][0])
        self.assertIn("used_pct", report["disks"][0])

        self.assertIn("stop_active", report["jarvis"])
        self.assertIn("daemon", report["jarvis"])
        self.assertIn("dashboard", report["jarvis"])
        self.assertIn("rag", report["jarvis"])

        # Missing ps, missing /proc/meminfo, missing getloadavg, and secret strings all degrade cleanly
        orig_proc = subprocess.CompletedProcess(["ps"], 0, "  123 proc_gsk_secret_token_999  1.5  2048\n", "")
        with (
            mock.patch.object(diagnostics.platform, "node", return_value="host-Bearer secret_bearer_9999"),
            mock.patch.object(diagnostics.shutil, "which", return_value="/usr/bin/ps"),
            mock.patch.object(diagnostics.subprocess, "run", return_value=orig_proc),
        ):
            scrubbed = diagnostics.scan_system(self.cfg)
        dumped = json.dumps(scrubbed)
        self.assertNotIn("gsk_secret_token_999", dumped)
        self.assertNotIn("secret_bearer_9999", dumped)

        with (
            mock.patch.object(diagnostics, "_parse_proc_meminfo", return_value=None),
            mock.patch.object(diagnostics.platform, "system", return_value="FreeBSD"),
            mock.patch.object(diagnostics.shutil, "which", return_value=None),
            mock.patch.object(diagnostics.os, "getloadavg", side_effect=OSError("unsupported"), create=True),
        ):
            fallback = diagnostics.scan_system(self.cfg)
        self.assertFalse(fallback["memory"]["available"])
        self.assertEqual(fallback["memory"]["source"], "unavailable")
        self.assertFalse(fallback["cpu"]["load_avg"]["available"])
        self.assertFalse(fallback["top_processes"]["available"])
        self.assertEqual(fallback["top_processes"]["reason"], "ps_not_found")
        self.assertEqual(fallback["top_processes"]["items"], [])

    def test_scan_cleanable_targets_dry_run_byte_accounting_and_preserves_files(self) -> None:
        now = time.time()
        pycache_dir = self.tmp / "pkg" / "__pycache__"
        pycache_dir.mkdir(parents=True, exist_ok=True)
        pyc = pycache_dir / "mod.cpython-311.pyc"
        pyc.write_bytes(b"a" * 120)

        tmp_dir = self.tmp / "scratch"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp_dir / "cache_item.tmp"
        tmp_file.write_bytes(b"b" * 45)
        secret_tmp = tmp_dir / "trace_gsk_secret_should_redact_8888.tmp"
        secret_tmp.write_bytes(b"c" * 30)

        old_log = self.tmp / "logs" / "old_runner.log"
        old_log.write_bytes(b"d" * 80)
        old_ts = now - (20 * 86400)
        os.utime(old_log, (old_ts, old_ts))

        # Protected / non-stale files that MUST NOT be selected
        fresh_log = self.tmp / "logs" / "today.log"
        fresh_log.write_bytes(b"e" * 60)
        audit_jsonl = self.tmp / "logs" / "actions.jsonl"
        audit_jsonl.write_bytes(b"f" * 90)
        os.utime(audit_jsonl, (old_ts, old_ts))
        protected_approval = self.tmp / "approvals" / "pending" / "req_1.tmp"
        protected_approval.parent.mkdir(parents=True, exist_ok=True)
        protected_approval.write_bytes(b"g" * 50)
        db_file = self.tmp / "data" / "money.db"
        db_file.write_bytes(b"h" * 70)

        report = diagnostics.scan_cleanable_targets(self.cfg, max_age_days=14, now_ts=now)
        self.assertTrue(report["ok"])
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["deleted"], 0)
        self.assertEqual(report["candidate_count"], 4)
        self.assertEqual(report["reclaimable_bytes"], 120 + 45 + 30 + 80)
        self.assertEqual(report["by_category"]["pycache"], {"count": 1, "bytes": 120})
        self.assertEqual(report["by_category"]["temp_files"], {"count": 2, "bytes": 75})
        self.assertEqual(report["by_category"]["stale_logs"], {"count": 1, "bytes": 80})

        serialized = json.dumps(report)
        self.assertNotIn("gsk_secret_should_redact_8888", serialized)
        self.assertNotIn("actions.jsonl", serialized)
        self.assertNotIn("today.log", serialized)
        self.assertNotIn("req_1.tmp", serialized)
        self.assertNotIn("money.db", serialized)

        # Dry-run MUST NOT delete anything on disk
        for fpath in (pyc, tmp_file, secret_tmp, old_log, fresh_log, audit_jsonl, protected_approval, db_file):
            self.assertTrue(fpath.is_file(), f"Missing after dry-run: {fpath}")

    def test_cleanable_path_containment_refuses_system_and_disallowed_roots(self) -> None:
        symlink_escape = self.tmp / "escape_link"
        symlink_escape.symlink_to("/etc")

        for bad_root in (
            "/",
            "/etc",
            "/usr",
            "/bin",
            f"{self.tmp}/../../etc",
            str(Path.home()),
            str(symlink_escape),
            str(self.tmp / "approvals"),
        ):
            with self.subTest(bad_root=bad_root):
                with self.assertRaises(diagnostics.UnsafeRootError):
                    diagnostics.scan_cleanable_targets(self.cfg, roots=[bad_root])

    def test_cleanable_stop_file_aborts_while_scan_system_reports_stop_state(self) -> None:
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        sys_report = diagnostics.scan_system(self.cfg)
        self.assertTrue(sys_report["jarvis"]["stop_active"])

        with self.assertRaises(KillSwitchActiveError):
            diagnostics.scan_cleanable_targets(self.cfg)


if __name__ == "__main__":
    unittest.main()

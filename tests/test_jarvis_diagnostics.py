"""Offline unit tests for Stage 7 cross-platform diagnostics & dry-run cleaner."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

from jarvis import approvals, cli as jarvis_cli, diagnostics, web_dashboard
from jarvis.config import load_config, setup_logger
from jarvis.safety import KillSwitchActiveError, verify_audit_chain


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
        bad_roots = [
            "/",
            "/etc",
            "/usr",
            "/bin",
            f"{self.tmp}/../../etc",
            str(Path.home()),
            str(self.tmp / "approvals"),
        ]
        if os.name == "nt":
            bad_roots.append(os.environ.get("SystemRoot", r"C:\Windows"))
        symlink_escape = self.tmp / "escape_link"
        try:
            symlink_escape.symlink_to("/etc")
            bad_roots.append(str(symlink_escape))
        except OSError:
            pass

        for bad_root in bad_roots:
            with self.subTest(bad_root=bad_root):
                with self.assertRaises(diagnostics.UnsafeRootError):
                    diagnostics.scan_cleanable_targets(self.cfg, roots=[bad_root])

    def test_cleanable_stop_file_aborts_while_scan_system_reports_stop_state(self) -> None:
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        sys_report = diagnostics.scan_system(self.cfg)
        self.assertTrue(sys_report["jarvis"]["stop_active"])

        with self.assertRaises(KillSwitchActiveError):
            diagnostics.scan_cleanable_targets(self.cfg)

    def test_cli_jarvis_diag_scan_and_dry_run_clean(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cli = repo_root / "jarvis-diag"
        self.assertTrue(cli.is_file())
        if os.name != "nt":
            self.assertTrue(os.access(cli, os.X_OK))
            syn = subprocess.run(["bash", "-n", str(cli)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, syn.stderr)
        cli_cmd = [sys.executable, "-m", "jarvis.diagnostics"] if os.name == "nt" else [str(cli)]

        raw_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
        isolated = copy.deepcopy(raw_cfg)
        isolated["paths"] = {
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
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        tmp_target = self.tmp / "scratch" / "stale.tmp"
        tmp_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target.write_bytes(b"z" * 64)

        env = dict(os.environ)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(repo_root)

        # Human scan
        p_scan = subprocess.run([*cli_cmd, "scan"], capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_scan.returncode, 0, p_scan.stderr)
        self.assertIn("JARVIS DIAGNOSTICS", p_scan.stdout)
        self.assertIn("OS:", p_scan.stdout)
        self.assertIn("RAM:", p_scan.stdout)

        # JSON scan
        p_scan_json = subprocess.run([*cli_cmd, "scan", "--json"], capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_scan_json.returncode, 0, p_scan_json.stderr)
        scan_data = json.loads(p_scan_json.stdout)
        self.assertTrue(scan_data["ok"])
        self.assertIn("cpu", scan_data)
        self.assertIn("memory", scan_data)
        self.assertIn("jarvis", scan_data)

        # Dry-run clean (human + json) never deletes candidate file
        p_clean_txt = subprocess.run([*cli_cmd, "clean", "--dry-run"], capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_clean_txt.returncode, 0, p_clean_txt.stderr)
        self.assertIn("NO FILES DELETED", p_clean_txt.stdout)
        self.assertIn("64 bytes", p_clean_txt.stdout)

        p_clean_json = subprocess.run(
            [*cli_cmd, "clean", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(p_clean_json.returncode, 0, p_clean_json.stderr)
        clean_data = json.loads(p_clean_json.stdout)
        self.assertTrue(clean_data["dry_run"])
        self.assertEqual(clean_data["deleted"], 0)
        self.assertEqual(clean_data["reclaimable_bytes"], 64)
        self.assertTrue(tmp_target.is_file())

        # Unsafe system root refused with exit code 1
        disallowed_root = os.environ.get("SystemRoot", r"C:\Windows") if os.name == "nt" else "/etc"
        p_bad_root = subprocess.run(
            [*cli_cmd, "clean", "--dry-run", "--root", disallowed_root, "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(p_bad_root.returncode, 1)
        self.assertEqual(json.loads(p_bad_root.stdout).get("status"), "unsafe_root")

        # STOP kill switch aborts clean with exit code 2
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        p_stop = subprocess.run(
            [*cli_cmd, "clean", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(p_stop.returncode, 2)
        self.assertEqual(json.loads(p_stop.stdout).get("status"), "stopped")

    def test_dashboard_api_diagnostics_loopback_and_non_loopback_auth(self) -> None:
        tmp_candidate = self.tmp / "scratch" / "api_dry.tmp"
        tmp_candidate.parent.mkdir(parents=True, exist_ok=True)
        tmp_candidate.write_bytes(b"q" * 32)

        def _fetch(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict]:
            req = urllib.request.Request(url, method="GET", headers=headers or {})
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8", errors="replace"))

        token = "jdb_diag_api_secret_5678"
        # 1) Loopback GET /api/diagnostics succeeds and optionally includes dry-run clean stats
        srv_local = web_dashboard.create_dashboard_server(
            self.cfg,
            host="127.0.0.1",
            port=0,
            token=token,
            logger=setup_logger("test.dash.diag.local", self.tmp / "logs" / "dash_diag_local.log"),
        )
        th_local = threading.Thread(target=srv_local.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th_local.start()
        try:
            base = f"http://127.0.0.1:{srv_local.server_port}"
            code, data = _fetch(base + "/api/diagnostics")
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertIn("os", data)
            self.assertIn("cpu", data)
            self.assertIn("memory", data)
            self.assertIn("jarvis", data)
            self.assertNotIn("clean_dry_run", data)

            code_c, data_c = _fetch(base + "/api/diagnostics?clean=1")
            self.assertEqual(code_c, 200)
            self.assertTrue(data_c["clean_dry_run"]["dry_run"])
            self.assertEqual(data_c["clean_dry_run"]["deleted"], 0)
            self.assertEqual(data_c["clean_dry_run"]["reclaimable_bytes"], 32)
            self.assertTrue(tmp_candidate.is_file())
        finally:
            srv_local.shutdown()
            srv_local.server_close()

        # 2) Non-loopback bind enforces Bearer / X-Jarvis-Token auth on GET /api/diagnostics
        srv_remote = web_dashboard.create_dashboard_server(
            self.cfg,
            host="0.0.0.0",
            port=0,
            token=token,
            logger=setup_logger("test.dash.diag.remote", self.tmp / "logs" / "dash_diag_remote.log"),
        )
        th_remote = threading.Thread(target=srv_remote.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th_remote.start()
        try:
            base_r = f"http://127.0.0.1:{srv_remote.server_port}"
            code_unauth, err_payload = _fetch(base_r + "/api/diagnostics")
            self.assertEqual(code_unauth, 401)
            self.assertFalse(err_payload["ok"])

            code_auth, ok_payload = _fetch(
                base_r + "/api/diagnostics",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(code_auth, 200)
            self.assertTrue(ok_payload["ok"])
        finally:
            srv_remote.shutdown()
            srv_remote.server_close()

    def test_queue_clean_and_idempotent_post_approval_remediation_executor(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cli = repo_root / "jarvis-diag"
        raw_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
        isolated = copy.deepcopy(raw_cfg)
        isolated["paths"] = {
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
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        tmp_file = self.tmp / "scratch" / "clean_me.tmp"
        tmp_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file.write_bytes(b"x" * 100)
        pycache_dir = self.tmp / "pkg" / "__pycache__"
        pycache_dir.mkdir(parents=True, exist_ok=True)
        pyc_file = pycache_dir / "mod.pyc"
        pyc_file.write_bytes(b"y" * 50)
        keep_db = self.tmp / "data" / "money.db"
        keep_db.write_bytes(b"z" * 40)

        env = dict(os.environ)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(repo_root)

        cli_cmd = [sys.executable, "-m", "jarvis.diagnostics"] if os.name == "nt" else [str(cli)]

        # 1) ./jarvis-diag --queue-clean scans in dry-run mode and queues approval without deleting files
        p_q = subprocess.run(
            [*cli_cmd, "--queue-clean", "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(p_q.returncode, 0, p_q.stderr)
        q_data = json.loads(p_q.stdout)
        self.assertTrue(q_data["ok"])
        self.assertTrue(q_data["dry_run"])
        self.assertEqual(q_data["deleted"], 0)
        self.assertTrue(q_data["queued"])
        self.assertEqual(q_data["candidate_count"], 2)
        self.assertEqual(q_data["reclaimable_bytes"], 150)
        req_id = q_data["approval_id"]
        self.assertTrue(tmp_file.is_file())
        self.assertTrue(pyc_file.is_file())

        # 2) Explicit human approval deletes ONLY validated files, computes bytes, and hash-chains audit log
        res1 = approvals.approve_request(req_id, cfg=self.cfg, actor="cli")
        self.assertTrue(res1["ok"])
        self.assertTrue(res1["executed"])
        self.assertEqual(res1["result"]["deleted_count"], 2)
        self.assertEqual(res1["result"]["reclaimed_bytes"], 150)
        self.assertFalse(tmp_file.exists())
        self.assertFalse(pyc_file.exists())
        self.assertTrue(keep_db.is_file())

        chain = verify_audit_chain(self.tmp / "logs" / "actions.jsonl")
        self.assertTrue(chain["ok"])
        self.assertEqual(chain["status"], "verified")

        # 3) Re-approving same ID is strictly idempotent
        res2 = approvals.approve_request(req_id, cfg=self.cfg, actor="cli")
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["executed"])
        self.assertTrue(res2["already_executed"])

    def test_clean_safe_targets_blocks_stop_and_refuses_tampered_or_disallowed_paths(self) -> None:
        valid_tmp = self.tmp / "scratch" / "valid_victim.tmp"
        valid_tmp.parent.mkdir(parents=True, exist_ok=True)
        valid_tmp.write_bytes(b"v" * 20)

        # 1) STOP blocks both approval execution and --queue-clean
        pending_stop = approvals.request_approval(
            "clean_safe_targets",
            "test",
            "Clean valid temp under STOP",
            {"paths": [str(valid_tmp)]},
            cfg=self.cfg,
        )
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        with self.assertRaises(KillSwitchActiveError):
            approvals.approve_request(pending_stop.stem, cfg=self.cfg, actor="cli")
        self.assertTrue(valid_tmp.is_file())
        (self.tmp / "STOP").unlink()

        # 2) Tampered / disallowed / symlink / non-cleanable payloads are refused upfront WITHOUT deleting siblings
        non_clean_db = self.tmp / "data" / "precious.db"
        non_clean_db.write_bytes(b"db")
        bad_paths = [
            "/etc/passwd",
            f"{self.tmp}/../../etc/hosts",
            str(non_clean_db),
            str(self.tmp / "approvals" / "pending" / "item.tmp"),
        ]
        if os.name == "nt":
            bad_paths.append(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "drivers", "etc", "hosts"))
        sym_tmp = self.tmp / "scratch" / "sym.tmp"
        try:
            sym_tmp.symlink_to("/etc/passwd")
            bad_paths.append(str(sym_tmp))
        except OSError:
            pass

        for bad_path in bad_paths:
            with self.subTest(bad_path=bad_path):
                tampered_req = approvals.request_approval(
                    "clean_safe_targets",
                    "test",
                    "Tampered cleanup request",
                    {"paths": [str(valid_tmp), bad_path]},
                    cfg=self.cfg,
                )
                res = approvals.approve_request(tampered_req.stem, cfg=self.cfg, actor="cli")
                self.assertFalse(res["ok"])
                self.assertFalse(res["executed"])
                self.assertEqual(res["status"], "failed")
                # Even valid sibling file MUST remain untouched when any path in payload fails validation
                self.assertTrue(valid_tmp.is_file())
                self.assertTrue(non_clean_db.is_file())

    def test_export_diagnostic_bundle_manifest_redaction_stop_and_cli(self) -> None:
        junk_tmp = self.tmp / "scratch" / "bundle_keep.tmp"
        junk_tmp.parent.mkdir(parents=True, exist_ok=True)
        junk_tmp.write_bytes(b"diag-temp-bytes")

        private_doc = self.tmp / "data" / "private_notes.txt"
        private_doc.write_text("Top private diary note\n", encoding="utf-8")

        env_file = self.tmp / "config" / ".env"
        env_file.parent.mkdir(parents=True, exist_ok=True)
        env_secret = "gsk_envfilesecret_99887766"
        env_file.write_text(f"GROQ_API_KEY={env_secret}\n", encoding="utf-8")
        if os.name != "nt":
            os.chmod(env_file, 0o600)

        # 1) Default output path under data/bundles/jarvis_diag_<timestamp>.zip + SHA-256 manifest
        with mock.patch("jarvis.model_router.select_model", return_value={"ok": True, "provider": "offline_fallback", "model": None}) as m_select:
            default_res = diagnostics.export_diagnostic_bundle(cfg=self.cfg, repo_root=self.tmp)
        m_select.assert_called_once_with(config=self.cfg, probe_ollama=False)
        self.assertTrue(default_res["ok"])
        default_zip = Path(default_res["bundle_path"])
        self.assertTrue(default_zip.is_file())
        self.assertEqual(default_zip.parent, (self.tmp / "data" / "bundles").resolve(strict=False))
        self.assertRegex(default_zip.name, r"^jarvis_diag_\d{8}T\d{6}Z\.zip$")
        self.assertTrue(junk_tmp.is_file(), "Dry-run bundle scan must never delete files")

        with zipfile.ZipFile(default_zip, "r") as zf:
            names = set(zf.namelist())
            self.assertEqual(
                names,
                {
                    "system_scan.json",
                    "cleanable_dry_run.json",
                    "security_audit.json",
                    "router_state.json",
                    "manifest.json",
                },
            )
            self.assertNotIn(".env", names)
            self.assertNotIn("private_notes.txt", names)

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(manifest["schema_version"], diagnostics.BUNDLE_SCHEMA_VERSION)
            self.assertTrue(manifest["generated_at"].endswith("+00:00"))
            self.assertTrue(manifest["jarvis_version"])
            self.assertTrue(manifest["redacted"])
            for member_name, meta in manifest["files"].items():
                member_bytes = zf.read(member_name)
                self.assertEqual(len(member_bytes), meta["bytes"])
                self.assertEqual(hashlib.sha256(member_bytes).hexdigest(), meta["sha256"])

            clean_data = json.loads(zf.read("cleanable_dry_run.json").decode("utf-8"))
            self.assertTrue(clean_data["dry_run"])
            self.assertEqual(clean_data["deleted"], 0)
            for member_name in names:
                raw_txt = zf.read(member_name).decode("utf-8")
                self.assertNotIn(env_secret, raw_txt)
                self.assertNotIn("Top private diary note", raw_txt)

        # 2) Secret redaction across nested payloads + include_clean_dry_run=False
        fake_groq = "gsk_bundle_secret_1234567890"
        fake_gem = "AIzaSyFakeBundleSecret123456"
        fake_bearer = "Bearer bundle_jwt_secret_123456"
        fake_tg = "https://api.telegram.org/bot123456789:FakeTelegramSecretXYZ/sendMessage"
        injected_scan = {
            "ok": True,
            "node_note": f"{fake_groq} / {fake_bearer}",
            "nested": {"api_key": fake_gem, "webhook": fake_tg},
        }
        redacted_zip = self.tmp / "out" / "redacted_no_clean.zip"
        with (
            mock.patch.object(diagnostics, "scan_system", return_value=injected_scan),
            mock.patch(
                "jarvis.model_router.select_model",
                return_value={"ok": True, "provider": "gemini", "model": "gemini-2.5-flash", "token": "tok_secret_value"},
            ),
        ):
            no_clean_res = diagnostics.export_diagnostic_bundle(
                output_path=redacted_zip,
                include_clean_dry_run=False,
                cfg=self.cfg,
                repo_root=self.tmp,
            )
        self.assertTrue(no_clean_res["ok"])
        with zipfile.ZipFile(redacted_zip, "r") as zf:
            names = set(zf.namelist())
            self.assertNotIn("cleanable_dry_run.json", names)
            self.assertEqual(names, {"system_scan.json", "security_audit.json", "router_state.json", "manifest.json"})
            sys_json = json.loads(zf.read("system_scan.json").decode("utf-8"))
            self.assertEqual(sys_json["nested"]["api_key"], "[REDACTED]")
            router_json = json.loads(zf.read("router_state.json").decode("utf-8"))
            self.assertEqual(router_json["token"], "[REDACTED]")
            for member_name in names:
                content = zf.read(member_name).decode("utf-8")
                json.loads(content)
                for forbidden in (fake_groq, fake_gem, "bundle_jwt_secret_123456", "FakeTelegramSecretXYZ", "tok_secret_value"):
                    self.assertNotIn(forbidden, content)

        # 3) STOP abort & protected path refusal
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        stop_zip = self.tmp / "should_not_exist.zip"
        with self.assertRaises(KillSwitchActiveError):
            diagnostics.export_diagnostic_bundle(output_path=stop_zip, cfg=self.cfg)
        self.assertFalse(stop_zip.exists())
        (self.tmp / "STOP").unlink()

        with self.assertRaises(ValueError):
            diagnostics.export_diagnostic_bundle(output_path=env_file, cfg=self.cfg)

        # 4) CLI execution: ./jarvis-diag bundle --out <path> --json + jarvis.cli bundle + STOP exit 2
        repo_root = Path(__file__).resolve().parents[1]
        cli_cfg = _temp_cfg(self.tmp)
        isolated = copy.deepcopy(cli_cfg)
        isolated.pop("_resolved_paths", None)
        isolated.pop("_config_path", None)
        cfg_file = self.tmp / "config.json"
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        cli_zip = self.tmp / "cli_out" / "support_bundle.zip"
        sub_env = dict(os.environ)
        sub_env["JARVIS_CONFIG"] = str(cfg_file)
        sub_env["PYTHONPATH"] = str(repo_root)
        cmd = [str(repo_root / "jarvis-diag"), "bundle", "--out", str(cli_zip), "--json"]
        if os.name == "nt":
            cmd = [sys.executable, "-m", "jarvis.diagnostics", "bundle", "--out", str(cli_zip), "--json"]
        proc = subprocess.run(cmd, env=sub_env, capture_output=True, text=True, check=False, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        cli_payload = json.loads(proc.stdout)
        self.assertTrue(cli_payload["ok"])
        self.assertTrue(cli_zip.is_file())
        with zipfile.ZipFile(cli_zip, "r") as zf:
            self.assertIn("manifest.json", zf.namelist())

        unified_zip = self.tmp / "cli_out" / "unified_bundle.zip"
        with mock.patch.dict(os.environ, {"JARVIS_CONFIG": str(cfg_file)}, clear=False):
            buf_cli = []
            with mock.patch("builtins.print", side_effect=lambda *a, **kw: buf_cli.append(" ".join(str(x) for x in a))):
                rc_uni = jarvis_cli.main(["bundle", "--out", str(unified_zip), "--json"])
            self.assertEqual(rc_uni, 0)
            self.assertTrue(json.loads(buf_cli[-1])["ok"])
            self.assertTrue(unified_zip.is_file())

        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        proc_stop = subprocess.run(cmd, env=sub_env, capture_output=True, text=True, check=False, timeout=20)
        self.assertEqual(proc_stop.returncode, 2)
        self.assertEqual(json.loads(proc_stop.stdout)["status"], "stopped")


if __name__ == "__main__":
    unittest.main()

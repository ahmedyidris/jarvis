"""Offline unit tests for Stage 8 audit-log hash chaining, security self-audit, and ./jarvis-sec-audit CLI."""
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

from jarvis import project_status, security_audit
from jarvis.config import load_config
from jarvis.safety import (
    AUDIT_GENESIS_HASH,
    append_action,
    compute_audit_entry_hash,
    verify_audit_chain,
)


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


class SecurityHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_sec_test_"))
        self.cfg = _temp_cfg(self.tmp)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_audit_hash_chain_creation_and_tamper_detection(self) -> None:
        append_action(action="step_one", risk_level="safe_local", status="ok", detail={"x": 1}, cfg=self.cfg)
        append_action(action="step_two", risk_level="safe_local", status="ok", detail={"x": 2}, cfg=self.cfg)
        append_action(action="step_three", risk_level="read_only", status="ok", detail={"x": 3}, cfg=self.cfg)

        actions_path = self.tmp / "logs" / "actions.jsonl"
        lines = [json.loads(ln) for ln in actions_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["prev_hash"], AUDIT_GENESIS_HASH)
        self.assertEqual(lines[1]["prev_hash"], lines[0]["entry_hash"])
        self.assertEqual(lines[2]["prev_hash"], lines[1]["entry_hash"])
        for row in lines:
            self.assertEqual(row["entry_hash"], compute_audit_entry_hash(row))

        ok_res = verify_audit_chain(actions_path)
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["status"], "verified")
        self.assertEqual(ok_res["hashed_entries"], 3)
        self.assertEqual(ok_res["legacy_entries"], 0)

        # Modify a middle line's payload -> entry_hash_mismatch detected
        tampered = copy.deepcopy(lines)
        tampered[1]["detail"]["x"] = 999
        actions_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in tampered) + "\n", encoding="utf-8")
        bad_payload = verify_audit_chain(actions_path)
        self.assertFalse(bad_payload["ok"])
        self.assertEqual(bad_payload["status"], "tampered")
        self.assertEqual(bad_payload["failures"][0]["line"], 2)
        self.assertEqual(bad_payload["failures"][0]["reason"], "entry_hash_mismatch")

        # Delete middle line -> chain break (prev_hash_mismatch on remaining line 2)
        deleted = [lines[0], lines[2]]
        actions_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in deleted) + "\n", encoding="utf-8")
        bad_chain = verify_audit_chain(actions_path)
        self.assertFalse(bad_chain["ok"])
        self.assertEqual(bad_chain["status"], "tampered")
        self.assertEqual(bad_chain["failures"][0]["reason"], "prev_hash_mismatch")

        # Append unhashed line after hashed chain started -> rejected
        unhashed_tail = list(lines)
        unhashed_tail.append({"action": "injected", "status": "ok"})
        actions_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in unhashed_tail) + "\n", encoding="utf-8")
        bad_inject = verify_audit_chain(actions_path)
        self.assertFalse(bad_inject["ok"])
        self.assertEqual(bad_inject["failures"][0]["line"], 4)
        self.assertEqual(bad_inject["failures"][0]["reason"], "unhashed_entry_after_chain_start")

    def test_audit_chain_supports_legacy_unhashed_lines_and_transition(self) -> None:
        actions_path = self.tmp / "logs" / "actions.jsonl"
        legacy_rows = [
            {"timestamp": "2026-12-05T10:00:00+00:00", "action": "legacy_one", "status": "ok"},
            {"timestamp": "2026-12-05T10:05:00+00:00", "action": "legacy_two", "status": "ok"},
        ]
        actions_path.write_text("\n".join(json.dumps(r) for r in legacy_rows) + "\n", encoding="utf-8")

        legacy_only = verify_audit_chain(actions_path)
        self.assertTrue(legacy_only["ok"])
        self.assertEqual(legacy_only["status"], "legacy_only")
        self.assertEqual(legacy_only["legacy_entries"], 2)
        self.assertEqual(legacy_only["hashed_entries"], 0)

        # Appending new hashed actions after legacy lines succeeds and links cleanly
        append_action(action="new_chained_1", risk_level="safe_local", status="ok", cfg=self.cfg)
        append_action(action="new_chained_2", risk_level="safe_local", status="ok", cfg=self.cfg)
        mixed = verify_audit_chain(actions_path)
        self.assertTrue(mixed["ok"])
        self.assertEqual(mixed["status"], "verified")
        self.assertEqual(mixed["legacy_entries"], 2)
        self.assertEqual(mixed["hashed_entries"], 2)

        # Mutating the legacy boundary line immediately before chain start is ALSO caught
        raw_lines = actions_path.read_text(encoding="utf-8").splitlines()
        raw_lines[1] = json.dumps({"timestamp": "2026-12-05T10:05:00+00:00", "action": "legacy_tampered", "status": "ok"})
        actions_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        bad_boundary = verify_audit_chain(actions_path)
        self.assertFalse(bad_boundary["ok"])
        self.assertEqual(bad_boundary["failures"][0]["line"], 3)
        self.assertEqual(bad_boundary["failures"][0]["reason"], "prev_hash_mismatch")

    def test_security_audit_checks_permissions_dashboard_secrets_and_status(self) -> None:
        env_path = self.tmp / "config" / ".env"
        secret_tok = "gsk_super_secret_never_print_12345"
        dash_tok = "jdb_dash_secret_never_print_98765"
        env_path.write_text(
            f"GROQ_API_KEY={secret_tok}\nJARVIS_DASHBOARD_TOKEN={dash_tok}\n",
            encoding="utf-8",
        )
        os.chmod(env_path, 0o600)
        append_action(action="sec_init", risk_level="read_only", status="ok", cfg=self.cfg)

        # Clean isolated repo dir
        clean_repo = self.tmp / "repo"
        clean_repo.mkdir(parents=True, exist_ok=True)
        (clean_repo / "config.json").write_text('{"dashboard": {"host": "127.0.0.1"}}\n', encoding="utf-8")
        (clean_repo / "README.md").write_text("GROQ_API_KEY=gsk_your_real_key_here\n", encoding="utf-8")

        ok_audit = security_audit.run_security_audit(self.cfg, repo_root=clean_repo)
        self.assertTrue(ok_audit["ok"])
        self.assertEqual(ok_audit["status"], "pass")
        self.assertNotIn(secret_tok, json.dumps(ok_audit))
        self.assertNotIn(dash_tok, json.dumps(ok_audit))

        # ./jarvis-status surfaces Security: ok without network calls
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")):
            st_ok = project_status.collect_project_status(
                self.cfg,
                code_root=clean_repo,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
            )
            txt_ok = project_status.format_project_status(st_ok)
        self.assertIn("Security: ok", txt_ok)
        self.assertNotIn(secret_tok, txt_ok)

        # Unsafe .env permissions (0644) -> fail + Security: warn in status (POSIX hosts)
        if os.name != "nt":
            os.chmod(env_path, 0o644)
            bad_perm = security_audit.run_security_audit(self.cfg, repo_root=clean_repo)
            self.assertFalse(bad_perm["ok"])
            self.assertEqual(bad_perm["status"], "fail")
            perm_chk = {c["name"]: c for c in bad_perm["checks"]}["env_permissions"]
            self.assertEqual(perm_chk["status"], "fail")
            self.assertNotIn(secret_tok, json.dumps(bad_perm))

            with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")):
                st_warn = project_status.collect_project_status(
                    self.cfg,
                    code_root=clean_repo,
                    skip_tests=True,
                    test_count_override=0,
                    meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                )
                txt_warn = project_status.format_project_status(st_warn)
            self.assertIn("Security: warn", txt_warn)

            # Restore 0600 before continuing
            os.chmod(env_path, 0o600)
        (clean_repo / "README.md").write_text("Leaked key: AIzaRealLeakedKeyValue999999\n", encoding="utf-8")
        leak_audit = security_audit.run_security_audit(self.cfg, repo_root=clean_repo)
        self.assertFalse(leak_audit["ok"])
        leak_chk = {c["name"]: c for c in leak_audit["checks"]}["tracked_config_docs_secrets"]
        self.assertEqual(leak_chk["status"], "fail")
        self.assertNotIn("AIzaRealLeakedKeyValue999999", json.dumps(leak_audit))

        # Non-loopback bind without token enforcement fails
        unsafe_cfg = copy.deepcopy(self.cfg)
        unsafe_cfg["dashboard"]["host"] = "0.0.0.0"
        unsafe_cfg["dashboard"]["require_token_on_get_non_loopback"] = False
        (clean_repo / "README.md").write_text("# Clean\n", encoding="utf-8")
        bad_dash = security_audit.run_security_audit(unsafe_cfg, repo_root=clean_repo)
        dash_chk = {c["name"]: c for c in bad_dash["checks"]}["dashboard_auth"]
        self.assertEqual(dash_chk["status"], "fail")

    def test_cli_jarvis_sec_audit_outputs_and_exit_codes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cli = repo_root / "jarvis-sec-audit"
        self.assertTrue(cli.is_file())
        if os.name != "nt":
            self.assertTrue(os.access(cli, os.X_OK))
            syn = subprocess.run(["bash", "-n", str(cli)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, syn.stderr)
        cli_cmd = [sys.executable, "-m", "jarvis.security_audit"] if os.name == "nt" else [str(cli)]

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

        secret_tok = "gsk_cli_secret_should_never_show_5555"
        env_path = self.tmp / "config" / ".env"
        env_path.write_text(
            f"GROQ_API_KEY={secret_tok}\n"
            f"JARVIS_DASHBOARD_TOKEN=jdb_test_dashboard_token_12345\n",
            encoding="utf-8",
        )
        if os.name != "nt":
            os.chmod(env_path, 0o600)
        append_action(action="cli_check", risk_level="safe_local", status="ok", cfg=self.cfg)

        env = dict(os.environ)
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(repo_root)

        p_pass = subprocess.run(cli_cmd, capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_pass.returncode, 0, p_pass.stdout + p_pass.stderr)
        self.assertIn("JARVIS SECURITY AUDIT", p_pass.stdout)
        self.assertIn("Overall: PASS", p_pass.stdout)
        self.assertNotIn(secret_tok, p_pass.stdout)

        p_json = subprocess.run([*cli_cmd, "--json"], capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_json.returncode, 0, p_json.stderr)
        parsed = json.loads(p_json.stdout)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["status"], "pass")
        self.assertNotIn(secret_tok, p_json.stdout)

        # Trigger failure cleanly across all OSes (POSIX chmod or audit-log tamper on Windows)
        if os.name != "nt":
            os.chmod(env_path, 0o644)
            expected_fail_tag = "[FAIL] env_permissions"
        else:
            actions_path = self.tmp / "logs" / "actions.jsonl"
            row = json.loads(actions_path.read_text(encoding="utf-8").splitlines()[0])
            row["status"] = "tampered"
            actions_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            expected_fail_tag = "[FAIL] audit_log_chain"

        p_fail = subprocess.run(cli_cmd, capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p_fail.returncode, 1)
        self.assertIn("Overall: FAIL", p_fail.stdout)
        self.assertIn(expected_fail_tag, p_fail.stdout)
        self.assertNotIn(secret_tok, p_fail.stdout)

    def test_security_md_and_github_ci_workflow_present_and_clean(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        sec_md = repo_root / "SECURITY.md"
        ci_yml = repo_root / ".github" / "workflows" / "ci.yml"
        self.assertTrue(sec_md.is_file())
        self.assertTrue(ci_yml.is_file())

        sec_txt = sec_md.read_text(encoding="utf-8")
        for marker in ("Threat Model", "Trust Boundaries", "approvals.py", "Secret-Handling", "Reporting a Vulnerability"):
            self.assertIn(marker, sec_txt)

        ci_txt = ci_yml.read_text(encoding="utf-8")
        for expected in (
            "ubuntu-latest",
            "ubuntu-latest",
            "ubuntu-latest",
            '"3.11"',
            '"3.11"',
            "fail-fast: false",
            "pull_request:",
            "pip install --no-deps -e .",
            "jarvis-sec-audit",
            "python -m jarvis.security_audit --json",
            "pytest",
        ):
            self.assertIn(expected, ci_txt)
        self.assertNotIn("secrets.", ci_txt)

        real_audit = security_audit.run_security_audit(
            self.cfg,
            repo_root=repo_root,
        )
        tracked_chk = {c["name"]: c for c in real_audit["checks"]}["tracked_config_docs_secrets"]
        self.assertEqual(tracked_chk["status"], "pass", tracked_chk)

    def _assert_no_raw_secret_patterns(self, doc_name: str, txt: str) -> None:
        for line_no, line in enumerate(txt.splitlines(), 1):
            for rule_name, pat in security_audit._TRACKED_SECRET_RULES:
                self.assertIsNone(
                    pat.search(line),
                    f"Unexpected secret pattern {rule_name} in {doc_name}:{line_no}",
                )

    def test_flagship_readme_and_roadmap_exist_clean_and_cross_linked(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        readme = repo_root / "README.md"
        roadmap = repo_root / "docs" / "ROADMAP.md"
        self.assertTrue(readme.is_file())
        self.assertTrue(roadmap.is_file())

        readme_txt = readme.read_text(encoding="utf-8")
        roadmap_txt = roadmap.read_text(encoding="utf-8")

        for doc_name, txt in (("README.md", readme_txt), ("docs/ROADMAP.md", roadmap_txt)):
            self.assertIn("SECURITY.md", txt, f"{doc_name} must link SECURITY.md")
            self.assertIn("DECISIONS.md", txt, f"{doc_name} must link DECISIONS.md")
            self._assert_no_raw_secret_patterns(doc_name, txt)

        self.assertIn("docs/ROADMAP.md", readme_txt)
        for cli_name in ("./jarvis-daemon", "./jarvis-dashboard", "./jarvis-diag", "./jarvis-propose", "./jarvis-sec-audit", "./jarvis-status"):
            self.assertIn(cli_name, readme_txt)
        for phase in ("Phase I", "Phase II", "Phase III"):
            self.assertIn(phase, roadmap_txt)

    def test_phase3_spec_exists_cross_linked_and_secret_free(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        spec = repo_root / "docs" / "PHASE3_SPEC.md"
        roadmap = repo_root / "docs" / "ROADMAP.md"
        readme = repo_root / "README.md"
        self.assertTrue(spec.is_file(), f"Missing {spec}")

        spec_txt = spec.read_text(encoding="utf-8")
        roadmap_txt = roadmap.read_text(encoding="utf-8")
        readme_txt = readme.read_text(encoding="utf-8")
        self.assertIn("PHASE3_SPEC.md", roadmap_txt)
        self.assertIn("docs/PHASE3_SPEC.md", readme_txt)

        required_markers = (
            "SECURITY.md",
            "STOP",
            "ENABLE ROW LEVEL SECURITY",
            "FORCE ROW LEVEL SECURITY",
            "NOBYPASSRLS",
            "set_config('app.current_tenant'",
            "CREATE TABLE tenants",
            "CREATE TABLE users",
            "CREATE TABLE enrollment_tokens",
            "CREATE TABLE agents",
            "CREATE TABLE diagnostic_bundles",
            "CREATE TABLE approval_requests",
            "CREATE TABLE audit_events",
            "jarvis enroll",
            "Ed25519",
            "0600",
            "POST /v1/agents/enroll",
            "POST /v1/agents/token/refresh",
            "POST /v1/agents/heartbeat",
            "POST /v1/agents/{id}/bundles",
            "POST /v1/agents/{id}/audit-sync",
            "POST /v1/agents/{id}/approvals/{req_id}/result",
            "POST /v1/enrollment-tokens",
            "GET /v1/agents",
            "POST /v1/agents/{id}/commands/diag",
            "POST /v1/approvals",
            "POST /v1/approvals/{req_id}/approve",
            "GET /v1/audit-events/verify",
        )
        for marker in required_markers:
            self.assertIn(marker, spec_txt, f"docs/PHASE3_SPEC.md missing marker: {marker}")

        self.assertNotIn("secrets.", spec_txt)
        self._assert_no_raw_secret_patterns("docs/PHASE3_SPEC.md", spec_txt)

    def test_portable_workspace_path_resolution_without_hardcoded_home(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        raw_repo_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
        for k in ("jarvis_home", "clips_root", "clips_inbox", "clips_drafts", "clips_done"):
            self.assertNotIn("/home/ahmedyidris", raw_repo_cfg["paths"][k], f"Hardcoded dev path in config.json:{k}")
        self.assertEqual(raw_repo_cfg["paths"]["jarvis_home"], ".")

        # 1) JARVIS_ROOT + relative "." resolves STOP and actions.jsonl portably regardless of cwd
        other_cwd = self.tmp / "unrelated_cwd"
        other_cwd.mkdir(parents=True, exist_ok=True)
        ws = self.tmp / "ci_workspace"
        (ws / "logs").mkdir(parents=True, exist_ok=True)
        ws_cfg = copy.deepcopy(raw_repo_cfg)
        ws_cfg["paths"]["env_file"] = str(ws / "missing.env")
        (ws / "config.json").write_text(json.dumps(ws_cfg, indent=2), encoding="utf-8")
        append_action(
            action="portable_init",
            risk_level="read_only",
            status="ok",
            cfg={"paths": {"jarvis_home": str(ws), "logs_dir": "logs", "stop_file": "STOP"}},
        )

        with (
            mock.patch.dict(os.environ, {"JARVIS_CONFIG": "", "JARVIS_HOME": "", "JARVIS_ROOT": str(ws)}, clear=False),
            mock.patch("pathlib.Path.cwd", return_value=other_cwd),
        ):
            loaded = load_config()
            self.assertEqual(loaded["_resolved_paths"]["jarvis_home"], ws.resolve())
            self.assertEqual(loaded["_resolved_paths"]["stop_file"], ws.resolve() / "STOP")
            self.assertEqual(
                loaded["_resolved_paths"]["logs_dir"] / "actions.jsonl",
                ws.resolve() / "logs" / "actions.jsonl",
            )
            report = security_audit.run_security_audit()

        self.assertTrue(report["ok"], report)
        self.assertEqual(report["counts"]["fail"], 0, report)
        self.assertIn(report["status"], ("pass", "warn"), report)
        by_name = {c["name"]: c for c in report["checks"]}
        self.assertEqual(by_name["stop_kill_switch"]["status"], "pass")
        self.assertEqual(
            Path(by_name["stop_kill_switch"]["path"]).resolve(strict=False),
            (ws / "STOP").resolve(strict=False),
        )
        self.assertEqual(by_name["audit_log_chain"]["status"], "pass")
        self.assertEqual(by_name["audit_log_chain"]["chain"]["status"], "verified")
        self.assertEqual(
            Path(by_name["audit_log_chain"]["chain"]["path"]).resolve(strict=False),
            (ws / "logs" / "actions.jsonl").resolve(strict=False),
        )

        # 2) Legacy config with hardcoded /home/ahmedyidris/jarvis falls back cleanly when absent on host
        legacy_ws = self.tmp / "legacy_fallback_ws"
        (legacy_ws / "logs").mkdir(parents=True, exist_ok=True)
        legacy_cfg = copy.deepcopy(raw_repo_cfg)
        legacy_cfg["paths"]["jarvis_home"] = "/home/ahmedyidris/jarvis"
        legacy_cfg["paths"]["env_file"] = str(legacy_ws / "absent.env")
        legacy_cfg_path = legacy_ws / "config.json"
        legacy_cfg_path.write_text(json.dumps(legacy_cfg, indent=2), encoding="utf-8")

        orig_exists = Path.exists

        def _fake_exists(p: Path) -> bool:
            if p.as_posix().rstrip("/") == "/home/ahmedyidris/jarvis":
                return False
            return orig_exists(p)

        with (
            mock.patch.object(Path, "exists", _fake_exists),
            mock.patch.dict(os.environ, {"JARVIS_CONFIG": str(legacy_cfg_path), "JARVIS_HOME": "", "JARVIS_ROOT": ""}, clear=False),
        ):
            legacy_loaded = load_config()
            self.assertEqual(legacy_loaded["_resolved_paths"]["jarvis_home"], legacy_ws.resolve())
            self.assertEqual(legacy_loaded["_resolved_paths"]["stop_file"], legacy_ws.resolve() / "STOP")
            legacy_report = security_audit.run_security_audit(legacy_loaded, repo_root=legacy_ws)

        self.assertTrue(legacy_report["ok"], legacy_report)
        self.assertEqual(legacy_report["counts"]["fail"], 0, legacy_report)
        self.assertIn(legacy_report["status"], ("pass", "warn"), legacy_report)


if __name__ == "__main__":
    unittest.main()

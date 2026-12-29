"""Offline unit tests for Phase III Step 3 lease execution, renewal, release, and reporting."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis import cli as jarvis_cli, enroll, lease_worker
from jarvis.approvals import request_approval


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(enroll.load_config())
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


class _FakeHttpResp:
    def __init__(self, payload: dict | None = None, status: int = 200) -> None:
        self.status = status
        self._body = b"" if payload is None else json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class LeaseWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_lease_worker_test_"))
        self.cfg = _temp_cfg(self.tmp)
        self._offline_patch = mock.patch("jarvis.executors.is_offline_first", return_value=False)
        self._offline_patch.start()
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)
        (self.tmp / "approvals" / "pending").mkdir(parents=True, exist_ok=True)
        (self.tmp / "approvals" / "approved").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._offline_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _enroll_fixture(self, *, cfg: dict | None = None, state_dir: Path | None = None) -> dict:
        target_cfg = cfg or self.cfg

        def _fake_enroll_http(req, timeout=15):
            body = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResp(
                {
                    "agent_id": body["agent_id"],
                    "tenant_id": "tenant-acme",
                    "auth_mode": "jwt",
                    "heartbeat_interval_sec": 30,
                },
                status=201,
            )

        with mock.patch("urllib.request.urlopen", side_effect=_fake_enroll_http):
            res = enroll.enroll_agent(
                endpoint="https://control.example.com",
                tenant="acme",
                token="tok_enroll_lease_1234",
                cfg=target_cfg,
                state_dir=state_dir,
            )
        self.assertTrue(res["ok"])
        return res

    def test_unenrolled_rejection_and_stop_kill_switch_abort(self) -> None:
        # 1) Unenrolled agent fails closed without creating identity or touching network
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network")):
            r_exec = lease_worker.execute_lease({"lease_id": "lease_1", "task_type": "diag_scan"}, cfg=self.cfg)
            r_renew = lease_worker.renew_lease("lease_1", cfg=self.cfg)
            r_rel = lease_worker.release_lease("lease_1", cfg=self.cfg)
            r_rep = lease_worker.report_lease_result("lease_1", task_status="completed", cfg=self.cfg)
            r_cyc = lease_worker.process_lease_cycle(cfg=self.cfg)
        for res in (r_exec, r_renew, r_rel, r_rep, r_cyc):
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "not_enrolled")
        self.assertFalse((self.tmp / "config" / enroll.KEY_FILENAME).exists())

        # 2) STOP file supremacy aborts all lease operations cleanly (exit 2 on CLI, zero network)
        self._enroll_fixture()
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network under STOP")):
            s_exec = lease_worker.execute_lease({"lease_id": "lease_1", "task_type": "diag_scan"}, cfg=self.cfg)
            s_renew = lease_worker.renew_lease("lease_1", cfg=self.cfg)
            s_rel = lease_worker.release_lease("lease_1", cfg=self.cfg)
            s_rep = lease_worker.report_lease_result("lease_1", task_status="completed", cfg=self.cfg)
            s_wrk = lease_worker.run_worker(max_cycles=3, cfg=self.cfg)
        for res in (s_exec, s_renew, s_rel, s_rep, s_wrk):
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "stopped")
            self.assertTrue(res["stop_active"])

    def test_idempotent_lease_execution_retry_recovery_and_duplicate_skip(self) -> None:
        enrolled = self._enroll_fixture()
        agent_id = enrolled["agent_id"]

        # Deterministic idempotency key derivation across operations & attempts
        k_exec_1 = lease_worker.derive_idempotency_key(agent_id, "lease_dup_1", attempt=1, operation="execute")
        k_exec_1_again = lease_worker.derive_idempotency_key(agent_id, "lease_dup_1", attempt=1, operation="execute")
        k_exec_2 = lease_worker.derive_idempotency_key(agent_id, "lease_dup_1", attempt=2, operation="execute")
        k_res_1 = lease_worker.derive_idempotency_key(agent_id, "lease_dup_1", attempt=1, operation="result")
        self.assertEqual(k_exec_1, k_exec_1_again)
        self.assertNotEqual(k_exec_1, k_exec_2)
        self.assertNotEqual(k_exec_1, k_res_1)

        lease_item = {
            "lease_id": "lease_dup_1",
            "attempt": 1,
            "task_type": "diag_scan",
            "payload": {"include_processes": False},
        }
        exec_calls = 0
        seen_http: list[tuple[str, dict[str, str], dict]] = []

        def _count_scan(*_args, **_kwargs):
            nonlocal exec_calls
            exec_calls += 1
            return {
                "os": {"system": "Linux"},
                "memory": {"ram": {"available_mb": 4096}},
                "jarvis": {"stop_active": False},
                "disks": [],
            }

        # Cycle 1: local scan executes once, result POST hits 503 -> persisted as executed but NOT reported
        def _http_503(req, timeout=15):
            headers = {k.lower(): v for k, v in req.header_items()}
            body = json.loads(req.data.decode("utf-8"))
            seen_http.append((req.full_url, headers, body))
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                {},
                io.BytesIO(b'{"error":"temporary outage"}'),
            )

        with (
            mock.patch.object(lease_worker, "scan_system", side_effect=_count_scan),
            mock.patch("urllib.request.urlopen", side_effect=_http_503),
        ):
            retry_fail = lease_worker.process_lease_cycle(
                lease_item,
                token="sess_secret_retry_111",
                cfg=self.cfg,
            )

        self.assertFalse(retry_fail["ok"])
        self.assertEqual(retry_fail["status"], "http_error")
        self.assertEqual(exec_calls, 1)
        self.assertFalse(retry_fail["duplicate"])
        self.assertTrue(retry_fail["re_executed"])
        first_idem = seen_http[0][2]["idempotency_key"]
        self.assertEqual(seen_http[0][1]["idempotency-key"], first_idem)

        # Cycle 2: retry same lease_id + attempt -> DOES NOT re-execute task, reuses exact same result idempotency key!
        def _http_ok(req, timeout=15):
            headers = {k.lower(): v for k, v in req.header_items()}
            body = json.loads(req.data.decode("utf-8"))
            seen_http.append((req.full_url, headers, body))
            return _FakeHttpResp({"recorded_status": "completed", "access_token": "jwt_secret_leak_check"}, status=200)

        with (
            mock.patch.object(lease_worker, "scan_system", side_effect=_count_scan),
            mock.patch("urllib.request.urlopen", side_effect=_http_ok),
        ):
            retry_ok = lease_worker.process_lease_cycle(
                lease_item,
                token="sess_secret_retry_111",
                cfg=self.cfg,
            )

        self.assertTrue(retry_ok["ok"])
        self.assertEqual(retry_ok["status"], "reported")
        self.assertEqual(exec_calls, 1, "Task must not re-execute on result retry")
        self.assertTrue(retry_ok["duplicate"])
        self.assertFalse(retry_ok["re_executed"])
        self.assertEqual(seen_http[1][2]["idempotency_key"], first_idem)
        self.assertEqual(seen_http[1][1]["idempotency-key"], first_idem)

        # Cycle 3: duplicate delivery after already_completed -> skips BOTH re-execution and duplicate POST!
        with (
            mock.patch.object(lease_worker, "scan_system", side_effect=AssertionError("must not re-execute")),
            mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not re-POST completed report")),
        ):
            dup_res = lease_worker.process_lease_cycle(lease_item, cfg=self.cfg)
        self.assertTrue(dup_res["ok"])
        self.assertEqual(dup_res["status"], "already_completed")
        self.assertTrue(dup_res["duplicate"])
        self.assertFalse(dup_res["re_executed"])

        # Secrets and private key never leaked into ledger or return payloads
        priv_val = json.loads(Path(enrolled["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]
        ledger_txt = Path(retry_ok["ledger_path"]).read_text(encoding="utf-8")
        for s in ("sess_secret_retry_111", priv_val, "jwt_secret_leak_check"):
            self.assertNotIn(s, ledger_txt)
            self.assertNotIn(s, json.dumps(retry_ok))

    def test_renew_release_http_errors_bundle_approval_boundaries_and_dry_run(self) -> None:
        enrolled = self._enroll_fixture()
        priv_val = json.loads(Path(enrolled["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]

        # 1) --dry-run renew / release / report makes zero network calls and scrubs tokens
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("dry-run must not hit network")):
            dry_renew = lease_worker.renew_lease("lease_77", token="tok_dry_leak_77", dry_run=True, cfg=self.cfg)
            dry_rel = lease_worker.release_lease("lease_77", token="tok_dry_leak_77", dry_run=True, cfg=self.cfg)
            dry_cyc = lease_worker.process_lease_cycle(
                {"lease_id": "lease_77", "task_type": "diag_scan"},
                token="tok_dry_leak_77",
                dry_run=True,
                cfg=self.cfg,
            )
        self.assertTrue(dry_renew["ok"])
        self.assertEqual(dry_renew["endpoint"], "https://control.example.com/v1/agents/leases/lease_77/renew")
        self.assertTrue(dry_rel["ok"])
        self.assertEqual(dry_rel["endpoint"], "https://control.example.com/v1/agents/leases/lease_77/release")
        self.assertTrue(dry_cyc["ok"])
        self.assertEqual(dry_cyc["status"], "dry_run")
        for blob in (json.dumps(dry_renew), json.dumps(dry_rel), json.dumps(dry_cyc)):
            self.assertNotIn("tok_dry_leak_77", blob)
            self.assertNotIn(priv_val, blob)

        # 2) Renew (200) -> Bundle exec -> Report (200) full cycle via poll_lease
        seen_urls: list[str] = []

        def _fake_flow(req, timeout=15):
            seen_urls.append(req.full_url)
            if req.full_url.endswith("/v1/agents/lease"):
                return _FakeHttpResp(
                    {"lease": {"lease_id": "lease_bundle_1", "task_type": "diag_bundle", "attempt": 1}},
                    status=200,
                )
            if req.full_url.endswith("/leases/lease_bundle_1/renew"):
                return _FakeHttpResp({"expires_at": "2026-12-07T20:10:00+00:00"}, status=200)
            if req.full_url.endswith("/leases/lease_bundle_1/result"):
                body = json.loads(req.data.decode("utf-8"))
                self.assertEqual(body["status"], "completed")
                self.assertTrue(body["result"]["ok"])
                return _FakeHttpResp({"recorded_status": "completed"}, status=200)
            raise AssertionError(f"Unexpected URL {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=_fake_flow):
            bundle_res = lease_worker.process_lease_cycle(
                renew_before_exec=True,
                token="tok_live_bundle_555",
                cfg=self.cfg,
            )
        self.assertTrue(bundle_res["ok"])
        self.assertTrue(bundle_res["task_ok"])
        self.assertEqual(bundle_res["status"], "reported")
        self.assertEqual(
            seen_urls,
            [
                "https://control.example.com/v1/agents/lease",
                "https://control.example.com/v1/agents/leases/lease_bundle_1/renew",
                "https://control.example.com/v1/agents/leases/lease_bundle_1/result",
            ],
        )
        bundle_zip = Path(bundle_res["execution"]["result"]["bundle_path"])
        self.assertTrue(bundle_zip.is_file())

        # 3) Approval boundary checks: never auto-approves, never cross-approves wrong approval_id, refuses unimplemented
        unrelated_approved = request_approval("post_public", "test", "Other post", {"platform": "yt"}, cfg=self.cfg)
        approved_dir = self.tmp / "approvals" / "approved"
        moved_other = approved_dir / unrelated_approved.name
        shutil.move(str(unrelated_approved), str(moved_other))

        # Requesting specific missing approval_id must NOT consume unrelated_approved!
        refused_mismatch = lease_worker.execute_lease(
            {
                "lease_id": "lease_app_mismatch",
                "task_type": "approved_action",
                "approval_id": "req_missing_999",
                "payload": {"action_type": "post_public", "platform": "tiktok"},
            },
            cfg=self.cfg,
        )
        self.assertFalse(refused_mismatch["ok"])
        self.assertEqual(refused_mismatch["status"], "refused_approval")
        self.assertTrue(moved_other.is_file(), "Unrelated approved request must remain untouched")

        # Matching approval_id executes via jarvis/executors cleanly once
        req_match = request_approval("post_public", "test", "Approved lease post", {"platform": "instagram"}, cfg=self.cfg)
        moved_match = approved_dir / req_match.name
        shutil.move(str(req_match), str(moved_match))
        ok_approved = lease_worker.execute_lease(
            {
                "lease_id": "lease_app_ok",
                "task_type": "approved_action",
                "approval_id": req_match.stem,
                "payload": {"action_type": "post_public"},
            },
            cfg=self.cfg,
        )
        self.assertTrue(ok_approved["ok"])
        self.assertEqual(ok_approved["status"], "completed")
        self.assertEqual(json.loads(moved_match.read_text(encoding="utf-8"))["status"], "executed")

        # Disallowed/unimplemented tasks refuse cleanly
        for bad_type in ("spend_money", "shell_exec"):
            bad_res = lease_worker.execute_lease({"lease_id": f"lease_{bad_type}", "task_type": bad_type}, cfg=self.cfg)
            self.assertFalse(bad_res["ok"])
            self.assertEqual(bad_res["status"], "refused_unsupported")

        # 4) HTTP 409 Conflict, 404 Not Found, 401/403 Auth Error, 429 Rate Limit, Network error, Release 204
        for code, expected_status in ((409, "conflict"), (404, "not_found"), (401, "auth_error"), (403, "auth_error")):
            def _raise_http(req, timeout=15, _c=code):
                raise urllib.error.HTTPError(
                    req.full_url,
                    _c,
                    "err",
                    {},
                    io.BytesIO(f'{{"err":"tok_secret_echo_99 {priv_val}"}}'.encode("utf-8")),
                )

            with mock.patch("urllib.request.urlopen", side_effect=_raise_http):
                res_err = lease_worker.renew_lease("lease_err", token="tok_secret_echo_99", cfg=self.cfg)
            self.assertFalse(res_err["ok"])
            self.assertEqual(res_err["status"], expected_status)
            self.assertEqual(res_err["http_status"], code)
            self.assertFalse(res_err["retryable"])
            self.assertNotIn("tok_secret_echo_99", json.dumps(res_err))
            self.assertNotIn(priv_val, json.dumps(res_err))

        def _raise_429(req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "17"},
                io.BytesIO(b'{"err":"slow down"}'),
            )

        with mock.patch("urllib.request.urlopen", side_effect=_raise_429):
            res_429 = lease_worker.report_lease_result("lease_err", task_status="completed", cfg=self.cfg)
        self.assertFalse(res_429["ok"])
        self.assertEqual(res_429["status"], "rate_limited")
        self.assertEqual(res_429["http_status"], 429)
        self.assertEqual(res_429["retry_after_sec"], 17)
        self.assertTrue(res_429["retryable"])

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline tok_secret_echo_99")):
            net_err = lease_worker.release_lease("lease_err", token="tok_secret_echo_99", cfg=self.cfg)
        self.assertFalse(net_err["ok"])
        self.assertEqual(net_err["status"], "network_error")
        self.assertTrue(net_err["retryable"])
        self.assertNotIn("tok_secret_echo_99", json.dumps(net_err))

        # 204 release + release_on_failure flow
        def _release_204(req, timeout=15):
            if req.full_url.endswith("/result"):
                raise urllib.error.URLError("cannot reach result endpoint")
            if req.full_url.endswith("/release"):
                return _FakeHttpResp(None, status=204)
            raise AssertionError(f"Unexpected URL {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=_release_204):
            rel_fail_res = lease_worker.process_lease_cycle(
                {"lease_id": "lease_rel_204", "task_type": "audit_verify", "attempt": 1},
                release_on_failure=True,
                cfg=self.cfg,
            )
        self.assertFalse(rel_fail_res["ok"])
        self.assertEqual(rel_fail_res["report"]["status"], "network_error")
        self.assertTrue(rel_fail_res["release"]["ok"])
        self.assertEqual(rel_fail_res["release"]["status"], "released")

        # Unsafe lease_id traversal rejected cleanly
        bad_id_res = lease_worker.renew_lease("../etc/passwd", cfg=self.cfg)
        self.assertFalse(bad_id_res["ok"])
        self.assertEqual(bad_id_res["status"], "invalid_request")

    def test_cross_platform_home_resolution_and_cli_entrypoints(self) -> None:
        ws_root = self.tmp / "ws_worker"
        (ws_root / "logs").mkdir(parents=True, exist_ok=True)
        ws_cfg_data = copy.deepcopy(self.cfg)
        ws_cfg_data.pop("_resolved_paths", None)
        ws_cfg_data.pop("_config_path", None)
        ws_cfg_data["paths"]["jarvis_home"] = "."
        ws_cfg_data["paths"]["env_file"] = "~/.config/jarvis/.env"
        (ws_root / "config.json").write_text(json.dumps(ws_cfg_data, indent=2), encoding="utf-8")

        with mock.patch.dict(
            os.environ,
            {"JARVIS_CONFIG": "", "JARVIS_HOME": "", "JARVIS_ROOT": str(ws_root)},
            clear=False,
        ):
            self._enroll_fixture(cfg=enroll.load_config())
            tok = "cli_worker_secret_tok_987"

            with (
                mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")),
                mock.patch.dict(os.environ, {"JARVIS_WORKER_TOK": tok}, clear=False),
            ):
                out_renew = io.StringIO()
                with contextlib.redirect_stdout(out_renew):
                    rc_r = jarvis_cli.main(
                        [
                            "worker",
                            "--action",
                            "renew",
                            "--lease-id",
                            "lease_cli_1",
                            "--token-env",
                            "JARVIS_WORKER_TOK",
                            "--dry-run",
                            "--json",
                        ]
                    )
                self.assertEqual(rc_r, 0)
                parsed_r = json.loads(out_renew.getvalue())
                self.assertTrue(parsed_r["ok"])
                self.assertEqual(parsed_r["status"], "dry_run")
                self.assertEqual(
                    Path(parsed_r["ledger_path"]).resolve(strict=False),
                    (ws_root / "data" / "agent" / lease_worker.LEASE_STATE_FILENAME).resolve(strict=False),
                )
                self.assertNotIn(tok, out_renew.getvalue())

                out_plain = io.StringIO()
                with contextlib.redirect_stdout(out_plain):
                    rc_p = lease_worker.main(
                        ["--once", "--lease-id", "lease_cli_1", "--token", tok, "--dry-run"]
                    )
                self.assertEqual(rc_p, 0)
                self.assertIn("JARVIS LEASE WORKER", out_plain.getvalue())
                self.assertNotIn(tok, out_plain.getvalue())

            # STOP triggers exit code 2 on CLI
            (ws_root / "STOP").write_text("stop\n", encoding="utf-8")
            out_stop = io.StringIO()
            with contextlib.redirect_stdout(out_stop):
                rc_stop = lease_worker.main(["--once", "--dry-run", "--json"])
            self.assertEqual(rc_stop, 2)
            self.assertEqual(json.loads(out_stop.getvalue())["status"], "stopped")

        # USERPROFILE fallback with cleared HOME and missing Path.home() -> exit 1 not_enrolled
        user_profile = self.tmp / "win_profile_worker"
        user_profile.mkdir(parents=True, exist_ok=True)
        with (
            mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")),
            mock.patch.dict(
                os.environ,
                {"JARVIS_CONFIG": "", "JARVIS_ROOT": "", "JARVIS_HOME": "", "HOME": "", "USERPROFILE": str(user_profile)},
                clear=False,
            ),
        ):
            out_un = io.StringIO()
            with contextlib.redirect_stdout(out_un):
                rc_un = lease_worker.main(["--action", "release", "--lease-id", "lease_missing", "--json"])
            self.assertEqual(rc_un, 1)
            un_json = json.loads(out_un.getvalue())
            self.assertEqual(un_json["status"], "not_enrolled")
            self.assertEqual(
                Path(un_json["state_path"]).resolve(strict=False),
                (user_profile / ".config" / "jarvis" / enroll.STATE_FILENAME).resolve(strict=False),
            )


if __name__ == "__main__":
    unittest.main()

"""Loopback HTTP server end-to-end integration tests for Phase III Steps 1-4."""
from __future__ import annotations

import concurrent.futures
import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest import mock

from jarvis import cli as jarvis_cli, enroll, heartbeat, lease_worker
from jarvis.safety import verify_audit_chain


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


class _ControlPlaneState:
    def __init__(self, stop_file: Path) -> None:
        self.lock = threading.Lock()
        self.stop_file = stop_file
        self.drop_stop_on_lease_poll = False
        self.leases_queue: list[dict] = []
        self.requests: list[tuple[str, dict[str, str], dict]] = []
        self.seen_idempotency: dict[str, dict] = {}
        self.enrolled_agents: dict[str, dict] = {}


def _start_mock_control_plane(state: _ControlPlaneState) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # pragma: no cover - quiet server logs
            return

        def _send_json(self, code: int, payload: dict | None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if code != 204 and payload is not None:
                self.wfile.write(json.dumps(payload).encode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            headers = {k.lower(): v for k, v in self.headers.items()}

            with state.lock:
                state.requests.append((self.path, headers, body))

                if self.path == "/v1/agents/enroll":
                    agent_id = str(body["agent_id"])
                    state.enrolled_agents[agent_id] = dict(body)
                    self._send_json(
                        201,
                        {
                            "agent_id": agent_id,
                            "tenant_id": "tenant-e2e",
                            "auth_mode": "jwt",
                            "heartbeat_interval_sec": 15,
                            "access_token": "jwt_e2e_ephemeral_token_secret",
                        },
                    )
                    return

                if self.path == "/v1/agents/heartbeat":
                    self._send_json(
                        200,
                        {
                            "server_time": "2026-12-07T23:10:00+00:00",
                            "heartbeat_interval_sec": 15,
                            "diag_commands": [],
                            "approved_actions": [],
                        },
                    )
                    return

                if self.path == "/v1/agents/lease":
                    if state.drop_stop_on_lease_poll:
                        state.stop_file.write_text("STOP_MID_CYCLE\n", encoding="utf-8")
                    if state.leases_queue:
                        lease = state.leases_queue.pop(0)
                        self._send_json(200, {"lease": lease})
                    else:
                        self._send_json(204, None)
                    return

                if self.path.startswith("/v1/agents/leases/") and self.path.endswith("/renew"):
                    self._send_json(200, {"expires_at": "2026-12-07T23:25:00+00:00"})
                    return

                if self.path.startswith("/v1/agents/leases/") and self.path.endswith("/release"):
                    self._send_json(204, None)
                    return

                if self.path.startswith("/v1/agents/leases/") and self.path.endswith("/result"):
                    idem = headers.get("idempotency-key") or body.get("idempotency_key") or ""
                    prior = state.seen_idempotency.get(idem)
                    if prior is not None:
                        self._send_json(200, {"recorded_status": prior["status"], "duplicate": True})
                        return
                    rec = {"status": body.get("status"), "body": body}
                    state.seen_idempotency[idem] = rec
                    self._send_json(200, {"recorded_status": body.get("status"), "duplicate": False})
                    return

            self._send_json(404, {"error": "not_found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


class Phase3EndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_p3_e2e_"))
        self.cfg = _temp_cfg(self.tmp)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)
        (self.tmp / "approvals" / "pending").mkdir(parents=True, exist_ok=True)
        (self.tmp / "approvals" / "approved").mkdir(parents=True, exist_ok=True)

        self.cfg_file = self.tmp / "config.json"
        isolated = copy.deepcopy(self.cfg)
        isolated.pop("_resolved_paths", None)
        isolated.pop("_config_path", None)
        isolated["paths"]["jarvis_home"] = "."
        isolated["paths"]["env_file"] = "config/.env"
        self.cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        self.server_state = _ControlPlaneState(self.tmp / "STOP")
        self.server, self.base_url, self.server_thread = _start_mock_control_plane(self.server_state)

    def tearDown(self) -> None:
        try:
            self.server.shutdown()
            self.server.server_close()
            self.server_thread.join(timeout=2.0)
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def test_e2e_loopback_enroll_heartbeat_renew_exec_report_release_and_redaction(self) -> None:
        boot_tok = "e2e_bootstrap_secret_1111"
        sess_tok = "e2e_session_secret_2222"
        self.server_state.leases_queue.append(
            {
                "lease_id": "lease_e2e_bundle_1",
                "attempt": 1,
                "task_type": "diag_bundle",
                "payload": {"include_clean_dry_run": True},
            }
        )

        env_patch = {
            "JARVIS_CONFIG": str(self.cfg_file),
            "JARVIS_E2E_BOOT": boot_tok,
            "JARVIS_E2E_SESS": sess_tok,
        }
        with mock.patch.dict(os.environ, env_patch, clear=False):
            # 1) Enroll via CLI
            out_enroll = io.StringIO()
            with contextlib.redirect_stdout(out_enroll):
                rc_e = jarvis_cli.main(
                    [
                        "enroll",
                        "--control-plane",
                        self.base_url,
                        "--tenant",
                        "acme-e2e",
                        "--token-env",
                        "JARVIS_E2E_BOOT",
                        "--json",
                    ]
                )
            self.assertEqual(rc_e, 0, out_enroll.getvalue())
            enrolled = json.loads(out_enroll.getvalue())
            self.assertTrue(enrolled["ok"])
            self.assertEqual(enrolled["status"], "enrolled")

            # 2) Heartbeat via CLI
            out_hb = io.StringIO()
            with contextlib.redirect_stdout(out_hb):
                rc_hb = jarvis_cli.main(
                    ["heartbeat", "--mode", "heartbeat", "--once", "--token-env", "JARVIS_E2E_SESS", "--json"]
                )
            self.assertEqual(rc_hb, 0, out_hb.getvalue())
            hb_res = json.loads(out_hb.getvalue())
            self.assertTrue(hb_res["ok"])

            # 3) Worker cycle via CLI: poll -> renew -> execute diag_bundle -> report result
            out_w = io.StringIO()
            with contextlib.redirect_stdout(out_w):
                rc_w = jarvis_cli.main(
                    ["worker", "--once", "--renew-before-exec", "--token-env", "JARVIS_E2E_SESS", "--json"]
                )
            self.assertEqual(rc_w, 0, out_w.getvalue())
            w_res = json.loads(out_w.getvalue())
            self.assertTrue(w_res["ok"])
            self.assertEqual(w_res["status"], "reported")
            cycle = w_res["last_cycle"]
            self.assertEqual(cycle["lease_id"], "lease_e2e_bundle_1")
            self.assertTrue(cycle["task_ok"])
            bundle_zip = Path(cycle["execution"]["result"]["bundle_path"])
            self.assertTrue(bundle_zip.is_file())

            # 4) Release another lease cleanly via CLI -> 204 released
            out_rel = io.StringIO()
            with contextlib.redirect_stdout(out_rel):
                rc_rel = jarvis_cli.main(
                    [
                        "worker",
                        "--action",
                        "release",
                        "--lease-id",
                        "lease_e2e_release_2",
                        "--reason",
                        f"abandon {sess_tok}",
                        "--token-env",
                        "JARVIS_E2E_SESS",
                        "--json",
                    ]
                )
            self.assertEqual(rc_rel, 0, out_rel.getvalue())
            rel_res = json.loads(out_rel.getvalue())
            self.assertTrue(rel_res["ok"])
            self.assertEqual(rel_res["status"], "released")

            # 5) Duplicate delivery of already_completed lease must NOT execute or hit result HTTP again
            req_count_before = len(self.server_state.requests)
            dup_res = lease_worker.process_lease_cycle(
                {"lease_id": "lease_e2e_bundle_1", "attempt": 1, "task_type": "diag_bundle"},
                token=sess_tok,
                cfg=self.cfg,
            )
            self.assertTrue(dup_res["ok"])
            self.assertEqual(dup_res["status"], "already_completed")
            self.assertTrue(dup_res["duplicate"])
            self.assertEqual(len(self.server_state.requests), req_count_before)

        # Verify request sequence on live HTTP server and audit hash chain
        paths_seen = [p for p, _h, _b in self.server_state.requests]
        self.assertEqual(
            paths_seen,
            [
                "/v1/agents/enroll",
                "/v1/agents/heartbeat",
                "/v1/agents/lease",
                "/v1/agents/leases/lease_e2e_bundle_1/renew",
                "/v1/agents/leases/lease_e2e_bundle_1/result",
                "/v1/agents/leases/lease_e2e_release_2/release",
            ],
        )
        audit_chain = verify_audit_chain(cfg=self.cfg)
        self.assertTrue(audit_chain["ok"], audit_chain)
        self.assertEqual(audit_chain["status"], "verified")

        # No secret tokens or private key material persisted or echoed
        priv_val = json.loads(Path(enrolled["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]
        persisted_blobs = "\n".join(
            [
                Path(enrolled["state_path"]).read_text(encoding="utf-8"),
                (self.tmp / "config" / lease_worker.LEASE_STATE_FILENAME).read_text(encoding="utf-8"),
                (self.tmp / "logs" / "actions.jsonl").read_text(encoding="utf-8"),
                out_enroll.getvalue(),
                out_hb.getvalue(),
                out_w.getvalue(),
                out_rel.getvalue(),
            ]
        )
        for secret_s in (boot_tok, sess_tok, priv_val, "jwt_e2e_ephemeral_token_secret"):
            self.assertNotIn(secret_s, persisted_blobs)

    def test_e2e_mid_cycle_stop_supremacy_cli_exit_codes_and_cred_url_refusal(self) -> None:
        env_patch = {"JARVIS_CONFIG": str(self.cfg_file), "JARVIS_E2E_CRED_TOK": "tok_cred_999"}
        with mock.patch.dict(os.environ, env_patch, clear=False):
            # Credential-embedded URL refused cleanly with exit 1 & no leaked password
            bad_url_out = io.StringIO()
            with contextlib.redirect_stdout(bad_url_out):
                rc_bad = jarvis_cli.main(
                    [
                        "enroll",
                        "--control-plane",
                        "https://alice:super_secret_pwd@127.0.0.1:9",
                        "--token",
                        "tok_cred_999",
                        "--json",
                    ]
                )
            self.assertEqual(rc_bad, 1)
            self.assertNotIn("super_secret_pwd", bad_url_out.getvalue())
            self.assertNotIn("tok_cred_999", bad_url_out.getvalue())

            # Invalid CLI bounds (--timeout 0, --max-cycles 0) return exit 1 cleanly as JSON
            for cmd_args in (
                ["heartbeat", "--timeout", "0", "--json"],
                ["worker", "--max-cycles", "0", "--json"],
                ["worker", "--timeout", "-2", "--json"],
            ):
                err_buf = io.StringIO()
                with contextlib.redirect_stdout(err_buf):
                    rc_inv = jarvis_cli.main(cmd_args)
                self.assertEqual(rc_inv, 1)
                self.assertFalse(json.loads(err_buf.getvalue())["ok"])

            # Forwarding --help reaches subcommand cleanly via jarvis CLI
            help_buf = io.StringIO()
            with contextlib.redirect_stdout(help_buf):
                with self.assertRaises(SystemExit) as help_ctx:
                    jarvis_cli.main(["worker", "--help"])
            self.assertEqual(help_ctx.exception.code, 0)
            self.assertIn("--renew-before-exec", help_buf.getvalue())

            # Enroll, then trigger STOP mid-cycle inside /v1/agents/lease response
            with contextlib.redirect_stdout(io.StringIO()):
                rc_enr = jarvis_cli.main(
                    ["enroll", "--control-plane", self.base_url, "--token", "tok_boot", "--json"]
                )
            self.assertEqual(rc_enr, 0)
            self.server_state.requests.clear()
            self.server_state.drop_stop_on_lease_poll = True
            self.server_state.leases_queue.append(
                {"lease_id": "lease_mid_stop", "attempt": 1, "task_type": "diag_scan"}
            )

            stop_out = io.StringIO()
            with contextlib.redirect_stdout(stop_out):
                rc_stop = jarvis_cli.main(
                    ["worker", "--max-cycles", "3", "--renew-before-exec", "--token-env", "JARVIS_E2E_CRED_TOK", "--json"]
                )
            self.assertEqual(rc_stop, 2)
            parsed_stop = json.loads(stop_out.getvalue())
            self.assertEqual(parsed_stop["status"], "stopped")
            self.assertTrue(parsed_stop["stop_active"])
            # Only /v1/agents/lease ran before STOP took effect; zero /renew, /result, or subsequent cycles!
            self.assertEqual([p for p, _h, _b in self.server_state.requests], ["/v1/agents/lease"])

    def test_e2e_concurrent_heartbeat_and_worker_state_locking_clean(self) -> None:
        # Enroll cleanly first
        res_enroll = enroll.enroll_agent(
            endpoint=self.base_url,
            tenant="acme-conc",
            token="tok_conc_boot",
            cfg=self.cfg,
        )
        self.assertTrue(res_enroll["ok"])
        state_path = Path(res_enroll["state_path"])
        ledger_path = Path(res_enroll["key_path"]).parent / lease_worker.LEASE_STATE_FILENAME

        def _hb_worker(i: int) -> bool:
            hb = heartbeat.send_heartbeat(token=f"tok_hb_{i}", cfg=self.cfg)
            return bool(hb["ok"])

        def _lease_exec_worker(i: int) -> bool:
            cyc = lease_worker.process_lease_cycle(
                {"lease_id": f"lease_conc_{i}", "attempt": 1, "task_type": "audit_verify"},
                token=f"tok_lease_{i}",
                cfg=self.cfg,
            )
            return bool(cyc["ok"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_hb_worker, i) for i in range(4)] + [
                pool.submit(_lease_exec_worker, i) for i in range(6)
            ]
            outcomes = [f.result(timeout=20) for f in futs]

        self.assertTrue(all(outcomes), f"Expected all concurrent tasks to succeed: {outcomes}")

        # Verify both JSON files are valid and retained all 6 distinct leases without lost updates
        identity_data = json.loads(state_path.read_text(encoding="utf-8"))
        ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(identity_data["status"], "enrolled")
        self.assertTrue(identity_data.get("last_heartbeat_at"))
        for i in range(6):
            rec = ledger_data["leases"].get(f"lease_conc_{i}")
            self.assertIsNotNone(rec, f"Lost concurrent lease update for lease_conc_{i}")
            self.assertTrue(rec["reported"])
            self.assertEqual(rec["lease_state"], "completed_reported")

        # Verify lock files are completely unlocked/released and removable
        for suffix in (".lock",):
            state_path.with_suffix(suffix).unlink(missing_ok=True)
            ledger_path.with_suffix(suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

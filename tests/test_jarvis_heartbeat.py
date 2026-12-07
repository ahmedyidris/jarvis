"""Offline unit tests for Phase III Step 2 agent heartbeat & lease/task polling."""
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

from jarvis import __version__, cli as jarvis_cli, enroll, heartbeat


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


class HeartbeatLeaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_hb_test_"))
        self.cfg = _temp_cfg(self.tmp)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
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
                token="tok_enroll_setup_1234",
                cfg=target_cfg,
                state_dir=state_dir,
            )
        self.assertTrue(res["ok"])
        return res

    def test_unenrolled_rejection_and_stop_kill_switch_abort(self) -> None:
        # 1) Unenrolled agent fails closed without touching network or creating keys
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network")):
            hb_unenrolled = heartbeat.send_heartbeat(cfg=self.cfg)
            lease_unenrolled = heartbeat.poll_lease(cfg=self.cfg)
        self.assertFalse(hb_unenrolled["ok"])
        self.assertEqual(hb_unenrolled["status"], "not_enrolled")
        self.assertFalse(lease_unenrolled["ok"])
        self.assertEqual(lease_unenrolled["status"], "not_enrolled")
        self.assertFalse((self.tmp / "config" / enroll.KEY_FILENAME).exists())

        # 2) Active STOP file aborts even after valid enrollment
        self._enroll_fixture()
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network under STOP")):
            hb_stopped = heartbeat.send_heartbeat(cfg=self.cfg)
            lease_stopped = heartbeat.poll_lease(cfg=self.cfg)
            loop_stopped = heartbeat.run_loop(max_cycles=3, cfg=self.cfg)
        self.assertFalse(hb_stopped["ok"])
        self.assertEqual(hb_stopped["status"], "stopped")
        self.assertTrue(hb_stopped["stop_active"])
        self.assertFalse(lease_stopped["ok"])
        self.assertEqual(lease_stopped["status"], "stopped")
        self.assertFalse(loop_stopped["ok"])
        self.assertEqual(loop_stopped["status"], "stopped")
        self.assertEqual(loop_stopped["cycles_completed"], 1)

    def test_heartbeat_lease_http_responses_bounded_loop_and_dry_run(self) -> None:
        enrolled = self._enroll_fixture()
        agent_id = enrolled["agent_id"]
        seen_calls: list[tuple[str, dict[str, str], dict]] = []

        # 1) --dry-run constructs signed payloads with zero network traffic
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("dry-run must not open network")):
            dry_res = heartbeat.run_loop(
                mode="both",
                max_cycles=1,
                token="tok_dry_opaque_999",
                dry_run=True,
                cfg=self.cfg,
            )
        self.assertTrue(dry_res["ok"])
        self.assertTrue(dry_res["dry_run"])
        self.assertEqual(dry_res["status"], "dry_run")
        self.assertEqual(dry_res["last_heartbeat"]["endpoint"], "https://control.example.com/v1/agents/heartbeat")
        self.assertEqual(dry_res["last_lease"]["endpoint"], "https://control.example.com/v1/agents/lease")
        self.assertNotIn("tok_dry_opaque_999", json.dumps(dry_res))

        # 2) Heartbeat 200 OK + Lease granted + Bounded 2-cycle loop ending in 204 no_work
        cycle_counter = {"hb": 0, "lease": 0}

        def fake_urlopen(req, timeout=15):
            headers = {k.lower(): v for k, v in req.header_items()}
            body = json.loads(req.data.decode("utf-8"))
            seen_calls.append((req.full_url, headers, body))
            if req.full_url.endswith("/heartbeat"):
                cycle_counter["hb"] += 1
                return _FakeHttpResp(
                    {
                        "server_time": "2026-12-07T14:55:00+00:00",
                        "heartbeat_interval_sec": 12,
                        "diag_commands": [{"command_id": "cmd_1", "mode": "scan"}],
                        "approved_actions": [],
                    },
                    status=200,
                )
            cycle_counter["lease"] += 1
            if cycle_counter["lease"] == 1:
                return _FakeHttpResp(
                    {
                        "lease": {
                            "lease_id": "lease_abc_123",
                            "task_type": "diag_bundle",
                            "expires_at": "2026-12-07T15:00:00+00:00",
                        },
                        "access_token": "jwt_must_never_leak_lease_resp",
                    },
                    status=200,
                )
            return _FakeHttpResp(None, status=204)

        sleep_calls: list[float] = []
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            loop_res = heartbeat.run_loop(
                mode="both",
                max_cycles=2,
                token="sess_tok_live_secret_888",
                cfg=self.cfg,
                sleep_fn=sleep_calls.append,
            )

        self.assertTrue(loop_res["ok"])
        self.assertEqual(loop_res["cycles_completed"], 2)
        self.assertEqual(sleep_calls, [12.0])
        self.assertEqual(loop_res["cycles"][0]["lease"]["status"], "lease_granted")
        self.assertEqual(loop_res["cycles"][0]["lease"]["lease"]["lease_id"], "lease_abc_123")
        self.assertEqual(loop_res["cycles"][1]["lease"]["status"], "no_work")
        self.assertFalse(loop_res["cycles"][1]["lease"]["lease_granted"])
        self.assertEqual(len(seen_calls), 4)
        for url, headers, body in seen_calls:
            self.assertEqual(headers["authorization"], "Bearer sess_tok_live_secret_888")
            self.assertEqual(headers["x-jarvis-agent-id"], agent_id)
            self.assertEqual(body["agent_id"], agent_id)
            self.assertTrue(headers["x-jarvis-signature"])
            if url.endswith("/heartbeat"):
                self.assertEqual(body["jarvis_version"], __version__)
                self.assertIn("ram_available_mb", body)
                self.assertIn("audit_head_hash", body)

        # Verify no secrets persisted into state or returned output
        priv_val = json.loads(Path(enrolled["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]
        state_txt = Path(enrolled["state_path"]).read_text(encoding="utf-8")
        dumped_loop = json.dumps(loop_res)
        for secret_str in ("sess_tok_live_secret_888", priv_val, "jwt_must_never_leak_lease_resp"):
            self.assertNotIn(secret_str, dumped_loop)
            self.assertNotIn(secret_str, state_txt)

        # 3) HTTP 401 auth error, 429 rate limit, 503 error, and offline network error
        def fake_401(req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(f'{{"error":"denied sess_tok_live_secret_888 key={priv_val}"}}'.encode("utf-8")),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_401):
            auth_res = heartbeat.send_heartbeat(token="sess_tok_live_secret_888", cfg=self.cfg)
        self.assertFalse(auth_res["ok"])
        self.assertEqual(auth_res["status"], "auth_error")
        self.assertEqual(auth_res["http_status"], 401)
        self.assertFalse(auth_res["retryable"])
        self.assertNotIn("sess_tok_live_secret_888", json.dumps(auth_res))
        self.assertNotIn(priv_val, json.dumps(auth_res))

        def fake_429(req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "42"},
                io.BytesIO(b'{"error":"slow down"}'),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_429):
            rate_res = heartbeat.poll_lease(cfg=self.cfg)
        self.assertFalse(rate_res["ok"])
        self.assertEqual(rate_res["status"], "rate_limited")
        self.assertEqual(rate_res["http_status"], 429)
        self.assertEqual(rate_res["retry_after_sec"], 42)
        self.assertTrue(rate_res["retryable"])

        def fake_503(req, timeout=15):
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"upstream down"))

        with mock.patch("urllib.request.urlopen", side_effect=fake_503):
            srv_res = heartbeat.send_heartbeat(cfg=self.cfg)
        self.assertFalse(srv_res["ok"])
        self.assertEqual(srv_res["status"], "http_error")
        self.assertEqual(srv_res["http_status"], 503)
        self.assertTrue(srv_res["retryable"])

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline sess_tok_live_secret_888")):
            net_res = heartbeat.poll_lease(token="sess_tok_live_secret_888", cfg=self.cfg)
        self.assertFalse(net_res["ok"])
        self.assertEqual(net_res["status"], "network_error")
        self.assertTrue(net_res["retryable"])
        self.assertNotIn("sess_tok_live_secret_888", json.dumps(net_res))

    def test_cross_platform_home_resolution_and_cli_entrypoints(self) -> None:
        ws_root = self.tmp / "ws_portable"
        (ws_root / "logs").mkdir(parents=True, exist_ok=True)
        ws_cfg_data = copy.deepcopy(self.cfg)
        ws_cfg_data.pop("_resolved_paths", None)
        ws_cfg_data.pop("_config_path", None)
        ws_cfg_data["paths"]["jarvis_home"] = "."
        ws_cfg_data["paths"]["env_file"] = "~/.config/jarvis/.env"
        (ws_root / "config.json").write_text(json.dumps(ws_cfg_data, indent=2), encoding="utf-8")

        # Enroll inside ws_root using JARVIS_ROOT and verify missing Path.home() fallback works
        with mock.patch.dict(
            os.environ,
            {"JARVIS_CONFIG": "", "JARVIS_HOME": "", "JARVIS_ROOT": str(ws_root)},
            clear=False,
        ):
            self._enroll_fixture(cfg=enroll.load_config())

            with mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")):
                dry_hb = heartbeat.send_heartbeat(dry_run=True)
            self.assertTrue(dry_hb["ok"])
            self.assertEqual(
                Path(dry_hb["state_path"]).resolve(strict=False),
                (ws_root / "data" / "agent" / enroll.STATE_FILENAME).resolve(strict=False),
            )

            # CLI dispatch via `jarvis heartbeat --once --dry-run --json` and `jarvis lease --dry-run --json`
            secret_tok = "cli_hb_opaque_token_654321"
            with mock.patch.dict(os.environ, {"JARVIS_HB_TEST_TOK": secret_tok}, clear=False):
                out_hb = io.StringIO()
                with contextlib.redirect_stdout(out_hb):
                    rc_hb = jarvis_cli.main(
                        ["heartbeat", "--once", "--token-env", "JARVIS_HB_TEST_TOK", "--dry-run", "--json"]
                    )
                self.assertEqual(rc_hb, 0)
                hb_json = json.loads(out_hb.getvalue())
                self.assertTrue(hb_json["ok"])
                self.assertNotIn(secret_tok, out_hb.getvalue())

                out_lease = io.StringIO()
                with contextlib.redirect_stdout(out_lease):
                    rc_lease = jarvis_cli.main(["lease", "--token-env", "JARVIS_HB_TEST_TOK", "--dry-run", "--json"])
                self.assertEqual(rc_lease, 0)
                lease_json = json.loads(out_lease.getvalue())
                self.assertTrue(lease_json["ok"])
                self.assertEqual(lease_json["mode"], "lease")
                self.assertNotIn(secret_tok, out_lease.getvalue())

                # Plain-text CLI output also masks secrets cleanly
                plain_out = io.StringIO()
                with contextlib.redirect_stdout(plain_out):
                    rc_plain = heartbeat.main(["--token-env", "JARVIS_HB_TEST_TOK", "--dry-run"])
                self.assertEqual(rc_plain, 0)
                self.assertIn("JARVIS AGENT HEARTBEAT", plain_out.getvalue())
                self.assertNotIn(secret_tok, plain_out.getvalue())

            # STOP exit code 2 via CLI
            (ws_root / "STOP").write_text("stop\n", encoding="utf-8")
            out_stop = io.StringIO()
            with contextlib.redirect_stdout(out_stop):
                rc_stop = heartbeat.main(["--dry-run", "--json"])
            self.assertEqual(rc_stop, 2)
            self.assertEqual(json.loads(out_stop.getvalue())["status"], "stopped")

        # USERPROFILE fallback under cleared HOME + missing Path.home() resolves cleanly + returns 1 if unenrolled
        user_profile_dir = self.tmp / "win_profile"
        user_profile_dir.mkdir(parents=True, exist_ok=True)
        with (
            mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")),
            mock.patch.dict(
                os.environ,
                {"JARVIS_CONFIG": "", "JARVIS_ROOT": "", "JARVIS_HOME": "", "HOME": "", "USERPROFILE": str(user_profile_dir)},
                clear=False,
            ),
        ):
            out_un = io.StringIO()
            with contextlib.redirect_stdout(out_un):
                rc_un = heartbeat.main(["--dry-run", "--json"])
            self.assertEqual(rc_un, 1)
            un_json = json.loads(out_un.getvalue())
            self.assertEqual(un_json["status"], "not_enrolled")
            self.assertEqual(
                Path(un_json["last_heartbeat"]["state_path"]).resolve(strict=False),
                (user_profile_dir / ".config" / "jarvis" / enroll.STATE_FILENAME).resolve(strict=False),
            )


if __name__ == "__main__":
    unittest.main()

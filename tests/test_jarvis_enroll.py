"""Offline unit tests for Phase III Step 1 Ed25519 identity & `jarvis enroll` client."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis import __version__, cli as jarvis_cli, enroll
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


class _FakeHttpResp:
    def __init__(self, payload: dict, status: int = 201) -> None:
        self.status = status
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class EnrollTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_enroll_test_"))
        self.cfg = _temp_cfg(self.tmp)
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        (self.tmp / "logs").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_identity_keypair_generation_and_idempotent_reload(self) -> None:
        for mode, patch_crypto in (
            ("native_or_default", False),
            ("stdlib_fallback", True),
        ):
            with self.subTest(mode=mode):
                state_dir = self.tmp / f"id_{mode}"
                ctx = (
                    mock.patch.object(enroll, "_import_cryptography_ed25519", return_value=None)
                    if patch_crypto
                    else contextlib.nullcontext()
                )
                with ctx:
                    first = enroll.load_or_create_identity(self.cfg, state_dir=state_dir)
                    self.assertTrue(first["created"])
                    self.assertRegex(first["public_key_fingerprint"], r"^[0-9a-f]{64}$")
                    self.assertTrue(first["agent_id"])
                    self.assertNotIn("private_key_b64", first)
                    self.assertNotIn("private_key", first)
                    if patch_crypto:
                        self.assertEqual(first["algorithm"], "ed25519-stdlib-fallback")

                    key_path = Path(first["key_path"])
                    self.assertTrue(key_path.is_file())
                    if os.name != "nt":
                        self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)

                    raw_key_json = json.loads(key_path.read_text(encoding="utf-8"))
                    pub_bytes = enroll._b64u_decode(raw_key_json["public_key_b64"])
                    self.assertEqual(hashlib.sha256(pub_bytes).hexdigest(), first["public_key_fingerprint"])

                    second = enroll.load_or_create_identity(self.cfg, state_dir=state_dir)
                    self.assertFalse(second["created"])
                    self.assertEqual(second["agent_id"], first["agent_id"])
                    self.assertEqual(second["public_key_ed25519"], first["public_key_ed25519"])
                    self.assertEqual(second["public_key_fingerprint"], first["public_key_fingerprint"])
                    self.assertEqual(second["algorithm"], first["algorithm"])

    def test_portable_identity_path_resolution_env_and_missing_home(self) -> None:
        ws_root = self.tmp / "ws_root"
        with mock.patch.dict(
            os.environ,
            {"JARVIS_CONFIG": "", "JARVIS_HOME": "", "JARVIS_ROOT": str(ws_root)},
            clear=False,
        ):
            p_root = enroll.resolve_enroll_paths()
        self.assertEqual(p_root["state_dir"], (ws_root / "data" / "agent").resolve())

        ws_home = self.tmp / "ws_home"
        with mock.patch.dict(
            os.environ,
            {"JARVIS_CONFIG": "", "JARVIS_ROOT": "", "JARVIS_HOME": str(ws_home)},
            clear=False,
        ):
            p_home = enroll.resolve_enroll_paths()
        self.assertEqual(p_home["state_dir"], (ws_home / "data" / "agent").resolve())

        custom_home = self.tmp / "custom_user_home"
        with (
            mock.patch.dict(
                os.environ,
                {
                    "JARVIS_CONFIG": "",
                    "JARVIS_ROOT": "",
                    "JARVIS_HOME": "",
                    "HOME": str(custom_home),
                    "USERPROFILE": str(custom_home),
                },
                clear=False,
            ),
            mock.patch("pathlib.Path.home", return_value=custom_home),
        ):
            p_user = enroll.resolve_enroll_paths()
        self.assertEqual(p_user["state_dir"], (custom_home / ".config" / "jarvis").resolve())

        with (
            mock.patch("pathlib.Path.home", side_effect=RuntimeError("Could not determine home directory.")),
            mock.patch.dict(
                os.environ,
                {"JARVIS_CONFIG": "", "JARVIS_ROOT": "", "JARVIS_HOME": "", "HOME": "", "USERPROFILE": str(custom_home)},
                clear=False,
            ),
        ):
            p_missing = enroll.resolve_enroll_paths()
        self.assertEqual(p_missing["state_dir"], (custom_home / ".config" / "jarvis").resolve())

    def test_enroll_outbound_signing_http_responses_stop_and_redaction(self) -> None:
        enroll_token = "tok_bootstrap_opaque_secret_xyz_9988"
        captured_reqs: list[tuple[str, dict[str, str], dict]] = []

        def fake_urlopen_ok(req, timeout=15):
            headers = {k.lower(): v for k, v in req.header_items()}
            body = json.loads(req.data.decode("utf-8"))
            captured_reqs.append((req.full_url, headers, body))
            return _FakeHttpResp(
                {
                    "agent_id": body["agent_id"],
                    "tenant_id": "tenant-acme",
                    "auth_mode": "jwt",
                    "access_token": "jwt_raw_access_secret_should_never_leak",
                    "heartbeat_interval_sec": 45,
                },
                status=201,
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_ok):
            res = enroll.enroll_agent(
                endpoint="https://control.example.com",
                tenant="acme",
                token=enroll_token,
                timeout_seconds=9.5,
                cfg=self.cfg,
            )

        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "enrolled")
        self.assertEqual(res["http_status"], 201)
        self.assertEqual(res["tenant_id"], "tenant-acme")
        self.assertEqual(res["heartbeat_interval_sec"], 45)
        self.assertEqual(len(captured_reqs), 1)
        url, headers, payload = captured_reqs[0]
        self.assertEqual(url, "https://control.example.com/v1/agents/enroll")
        self.assertEqual(headers["authorization"], f"Bearer {enroll_token}")
        self.assertEqual(headers["x-jarvis-agent-id"], payload["agent_id"])
        self.assertEqual(headers["x-jarvis-key-fingerprint"], payload["key_fingerprint"])
        self.assertTrue(headers["x-jarvis-signature"])
        self.assertEqual(payload["bootstrap_token"], enroll_token)
        self.assertEqual(payload["jarvis_version"], __version__)

        # Verify native Ed25519 signature when cryptography is installed
        crypto = enroll._import_cryptography_ed25519()
        if crypto is not None and payload["algorithm"] == "ed25519":
            ed25519_mod, _ = crypto
            pub_b64 = payload["public_key_ed25519"].split(":", 1)[1]
            pub_key = ed25519_mod.Ed25519PublicKey.from_public_bytes(enroll._b64u_decode(pub_b64))
            claim = f"{payload['agent_id']}:{payload['nonce']}:{payload['issued_at']}:acme:{url}".encode("utf-8")
            pub_key.verify(enroll._b64u_decode(payload["signature"]), claim)

        # Ensure raw secrets and private keys are absent from state, audit logs, and returned dict
        raw_priv = json.loads(Path(res["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]
        state_txt = Path(res["state_path"]).read_text(encoding="utf-8")
        actions_txt = (self.tmp / "logs" / "actions.jsonl").read_text(encoding="utf-8")
        dumped_res = json.dumps(res)
        for hidden in (enroll_token, raw_priv, "jwt_raw_access_secret_should_never_leak"):
            self.assertNotIn(hidden, dumped_res)
            self.assertNotIn(hidden, state_txt)
            self.assertNotIn(hidden, actions_txt)

        # HTTP 4xx/5xx error redacts echoed secrets cleanly
        def fake_http_err(req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(f'{{"error":"invalid token {enroll_token} priv={raw_priv}"}}'.encode("utf-8")),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_http_err):
            err_res = enroll.enroll_agent(
                endpoint="https://control.example.com/v1",
                token=enroll_token,
                cfg=self.cfg,
            )
        self.assertFalse(err_res["ok"])
        self.assertEqual(err_res["status"], "http_error")
        self.assertEqual(err_res["http_status"], 401)
        self.assertNotIn(enroll_token, json.dumps(err_res))
        self.assertNotIn(raw_priv, json.dumps(err_res))

        # Offline / connection failure degrades gracefully without leaking tokens
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError(f"unreachable {enroll_token}")):
            net_res = enroll.enroll_agent(
                endpoint="https://control.example.com",
                token=enroll_token,
                cfg=self.cfg,
            )
        self.assertFalse(net_res["ok"])
        self.assertEqual(net_res["status"], "network_error")
        self.assertNotIn(enroll_token, json.dumps(net_res))

        # STOP kill switch aborts immediately without touching network or keys
        (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call network under STOP")):
            with self.assertRaises(KillSwitchActiveError):
                enroll.enroll_agent(endpoint="https://control.example.com", dry_run=False, cfg=self.cfg)

    def test_cli_dry_run_token_env_redaction_and_exit_codes(self) -> None:
        cfg_file = self.tmp / "config.json"
        isolated = copy.deepcopy(self.cfg)
        isolated.pop("_resolved_paths", None)
        isolated.pop("_config_path", None)
        cfg_file.write_text(json.dumps(isolated, indent=2), encoding="utf-8")

        tok_env = "cli_enroll_secret_987654321"
        env_patch = {"JARVIS_CONFIG": str(cfg_file), "JARVIS_ENROLL_TEST_TOK": tok_env}

        with mock.patch.dict(os.environ, env_patch, clear=False):
            out = io.StringIO()
            err = io.StringIO()
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("dry-run must not open network")):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = jarvis_cli.main(
                        [
                            "enroll",
                            "--control-plane",
                            "https://control.example.org",
                            "--tenant",
                            "org-42",
                            "--token-env",
                            "JARVIS_ENROLL_TEST_TOK",
                            "--dry-run",
                            "--json",
                        ]
                    )
            self.assertEqual(rc, 0, err.getvalue())
            parsed = json.loads(out.getvalue())
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["dry_run"])
            self.assertTrue(parsed["token_provided"])
            priv_val = json.loads(Path(parsed["key_path"]).read_text(encoding="utf-8"))["private_key_b64"]
            self.assertNotIn(tok_env, out.getvalue())
            self.assertNotIn(priv_val, out.getvalue())
            self.assertNotIn(tok_env, err.getvalue())
            self.assertIn("JARVIS_ENROLL_TEST_TOK", os.environ)
            # Token was never written to config.json or state file
            self.assertNotIn(tok_env, cfg_file.read_text(encoding="utf-8"))

            # Plain-text --dry-run output never leaks private key or token
            plain_out = io.StringIO()
            with contextlib.redirect_stdout(plain_out):
                rc_plain = enroll.main(["--dry-run", "--token-env", "JARVIS_ENROLL_TEST_TOK"])
            self.assertEqual(rc_plain, 0)
            self.assertIn("JARVIS AGENT ENROLLMENT", plain_out.getvalue())
            self.assertNotIn(tok_env, plain_out.getvalue())
            self.assertNotIn(priv_val, plain_out.getvalue())

            # Missing endpoint on live enroll returns exit code 1 cleanly
            bad_out = io.StringIO()
            with contextlib.redirect_stdout(bad_out):
                rc_bad = enroll.main(["--json"])
            self.assertEqual(rc_bad, 1)
            self.assertEqual(json.loads(bad_out.getvalue())["status"], "invalid_config")

            # STOP returns exit code 2
            (self.tmp / "STOP").write_text("stop\n", encoding="utf-8")
            stop_out = io.StringIO()
            with contextlib.redirect_stdout(stop_out):
                rc_stop = enroll.main(["--dry-run", "--json"])
            self.assertEqual(rc_stop, 2)
            self.assertEqual(json.loads(stop_out.getvalue())["status"], "stopped")


if __name__ == "__main__":
    unittest.main()

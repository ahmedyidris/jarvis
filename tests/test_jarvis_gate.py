"""Contract tests for saved provider fixtures and offline smoke CLI checks."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

from jarvis import gate
from jarvis.brain import extract_groq_content
from jarvis.providers.gemini import _extract_candidate_text

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_SECRET_RE = re.compile(r"gsk_[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{12,}")


class JarvisGateContractTests(unittest.TestCase):
    def test_saved_provider_fixtures_redacted_and_parseable(self) -> None:
        parsers = {"gemini_response.json": _extract_candidate_text, "groq_response.json": extract_groq_content}
        found = 0
        for filename, parser in parsers.items():
            path = _FIXTURES_DIR / filename
            if not path.is_file():
                continue
            found += 1
            raw = path.read_text(encoding="utf-8")
            self.assertIsNone(_SECRET_RE.search(raw), f"Unredacted key pattern in {filename}")
            self.assertEqual(parser(json.loads(raw)), "OK.")
        self.assertGreaterEqual(found, 1)

    def test_gate_smoke_prints_pass_fail_with_latency_without_network(self) -> None:
        gate_sh = Path(__file__).resolve().parents[1] / "jarvis-gate"
        self.assertTrue(gate_sh.is_file())
        if os.name != "nt":
            self.assertEqual(subprocess.run(["bash", "-n", str(gate_sh)], capture_output=True, text=True).returncode, 0)

        class _Resp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def fake_urlopen(req, timeout=30):
            if "groq.com" in req.full_url:
                return _Resp((_FIXTURES_DIR / "groq_response.json").read_bytes())
            raise OSError("gemini down")

        buf = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="jarvis_gate_home_") as tmp_home:
            env = {
                "GEMINI_API_KEY": "AIza_fake_key",
                "GROQ_API_KEY": "gsk_fake_key",
                "HOME": tmp_home,
                "USERPROFILE": tmp_home,
            }
            drive, tail = os.path.splitdrive(tmp_home)
            if drive:
                env["HOMEDRIVE"] = drive
                env["HOMEPATH"] = tail or "\\"
            with mock.patch.dict("os.environ", env, clear=True):
                with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                    with contextlib.redirect_stdout(buf):
                        rc = gate.main(["smoke"])
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertRegex(out, r"FAIL gemini \d+ms:")
        self.assertRegex(out, r"PASS groq \d+ms")

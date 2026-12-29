from __future__ import annotations

import base64
import copy
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from jarvis.config import load_config, setup_logger
from jarvis.providers.gemini import GeminiHTTPError, GeminiProvider
from jarvis.voice import synthesize_speech
from jarvis.web_dashboard import create_dashboard_server


class Revive1227Tests(unittest.TestCase):
    def _make_cfg(self, tmp: Path) -> dict:
        cfg = copy.deepcopy(load_config())
        cfg["_resolved_paths"] = dict(cfg.get("_resolved_paths") or {})
        cfg["_resolved_paths"].update(
            {
                "jarvis_home": tmp,
                "data_dir": tmp / "data",
                "logs_dir": tmp / "logs",
                "memory_dir": tmp / "data" / "memory",
                "approvals_pending_dir": tmp / "approvals" / "pending",
                "approvals_approved_dir": tmp / "approvals" / "approved",
                "stop_file": tmp / "STOP",
                "env_file": tmp / ".env",
            }
        )
        for k in ("data_dir", "logs_dir", "memory_dir", "approvals_pending_dir", "approvals_approved_dir"):
            cfg["_resolved_paths"][k].mkdir(parents=True, exist_ok=True)
        return cfg

    def test_gemini_503_fails_fast_without_retries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_g503_") as td:
            cfg = self._make_cfg(Path(td))
            prov = GeminiProvider(cfg)
            err = urllib.error.HTTPError(
                url="https://example.invalid",
                code=503,
                msg="Service Unavailable",
                hdrs=None,
                fp=io.BytesIO(b'{"error":{"code":503,"message":"overloaded"}}'),
            )
            with (
                mock.patch("jarvis.providers.gemini._load_gemini_key", return_value="test-key"),
                mock.patch.object(prov, "_post_generate", side_effect=err) as m_post,
                mock.patch("jarvis.providers.gemini.time.sleep") as m_sleep,
            ):
                with self.assertRaises(GeminiHTTPError) as ctx:
                    prov.chat([{"role": "user", "content": "hi"}], max_tokens=5)
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(m_post.call_count, 1)
            self.assertEqual(m_sleep.call_count, 0)

    def test_strict_clone_never_silently_substitutes_other_engine(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_strict_cb_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            cfg.setdefault("voice", {})["strict_clone"] = True
            cfg["voice"]["chatterbox_enabled"] = True
            cfg["voice"]["egtts_enabled"] = True
            with (
                mock.patch(
                    "jarvis.voice.synthesize_with_chatterbox",
                    return_value={"ok": False, "engine": "chatterbox", "wav_path": None, "reason": "worker offline"},
                ),
                mock.patch("jarvis.voice.synthesize_with_piper") as m_piper,
                mock.patch("jarvis.voice.synthesize_with_kokoro") as m_kokoro,
            ):
                res = synthesize_speech("أهلاً يا أحمد", tmp / "out.wav", cfg, language="ar")
            self.assertFalse(res["ok"])
            self.assertEqual(res["engine"], "chatterbox")
            self.assertTrue(res.get("strict_clone"))
            self.assertIn("worker offline", res["reason"])
            m_piper.assert_not_called()
            m_kokoro.assert_not_called()

    def test_voice_tts_endpoint_returns_audio_and_reports_clone_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_tts_ep_") as td:
            tmp = Path(td)
            cfg = self._make_cfg(tmp)
            tok = "jdb_test_revive_token"
            server = create_dashboard_server(
                cfg,
                host="127.0.0.1",
                port=0,
                token=tok,
                logger=setup_logger("test.revive.tts", tmp / "logs" / "tts.log"),
            )
            th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{server.server_port}"
            wav_bytes = b"RIFF" + b"\x00" * 100
            try:
                def _fake_ok(text, out_path, _cfg, **_kw):
                    Path(out_path).write_bytes(wav_bytes)
                    return {"ok": True, "engine": "chatterbox", "voice": "ahmed-clone-ar", "wav_path": str(out_path)}

                req = urllib.request.Request(
                    base + "/api/voice/tts",
                    data=json.dumps({"text": "أهلاً", "language": "ar", "voice": "ahmed-clone-ar"}).encode(),
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                    method="POST",
                )
                with mock.patch("jarvis.voice.synthesize_speech", side_effect=_fake_ok):
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        body = json.loads(resp.read().decode())
                self.assertTrue(body["ok"])
                self.assertEqual(body["engine"], "chatterbox")
                self.assertEqual(body["wav_bytes"], len(wav_bytes))
                self.assertEqual(base64.b64decode(body["audio_b64"]), wav_bytes)

                def _fake_fail(text, out_path, _cfg, **_kw):
                    return {"ok": False, "engine": "chatterbox", "voice": "ahmed-clone-ar", "wav_path": None, "reason": "cb down"}

                req2 = urllib.request.Request(
                    base + "/api/voice/tts",
                    data=json.dumps({"text": "أهلاً", "language": "ar", "voice": "ahmed-clone-ar"}).encode(),
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                    method="POST",
                )
                with mock.patch("jarvis.voice.synthesize_speech", side_effect=_fake_fail):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req2, timeout=5)
                self.assertEqual(ctx.exception.code, 502)
                err_body = json.loads(ctx.exception.read().decode())
                self.assertFalse(err_body["ok"])
                self.assertIn("cb down", err_body["error"])
            finally:
                server.shutdown()
                server.server_close()
                th.join(timeout=2)

    def test_desktop_ui_revive_requirements(self) -> None:
        html = (Path(__file__).resolve().parent.parent / "desktop" / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<html lang="en" dir="ltr">', html)
        self.assertIn("Egyptian Arabic - Ahmed", html)
        self.assertNotIn("Ahmed Clone", html)
        self.assertNotIn("Arabic Clone", html)
        self.assertNotIn("speakFallback", html)
        self.assertNotIn("primaryModelSelect", html)
        self.assertNotIn("openrouterKeyInput", html)
        for st in ("idle", "listening", "thinking", "speaking", "error"):
            self.assertIn(f'data-state="{st}"', html)
        for step in ("Thinking…", "Researching…", "Writing…"):
            self.assertIn(step, html)

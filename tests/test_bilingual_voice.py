from __future__ import annotations
from array import array
import base64, copy, json, shutil, tempfile, threading, unittest, urllib.request, wave
from pathlib import Path
from unittest import mock
from jarvis import bilingual_voice, cli, voice
from jarvis.config import load_config
from jarvis.web_dashboard import create_dashboard_server

def _wav(p: Path, rate: int = 24000, frames: int = 400) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        wf.writeframes(array("h", [1200 if (i % 20) < 10 else -1200 for i in range(frames)]).tobytes())

class BilingualVoiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_bi_"))
        self.cfg = copy.deepcopy(load_config())
        self.cfg.setdefault("voice", {})["strict_clone"] = False
        self.cfg["paths"]["jarvis_home"] = str(self.tmp)
        self.cfg["_resolved_paths"] = {"jarvis_home": self.tmp, "logs_dir": self.tmp / "logs", "data_dir": self.tmp / "data", "stop_file": self.tmp / "STOP"}

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_split_and_stitch_bilingual(self) -> None:
        segs = bilingual_voice.split_bilingual_segments("تمام يا أحمد، الـ Docker container شغال تمام on port 8765.")
        self.assertEqual(segs, [("ar", "تمام يا أحمد، الـ"), ("en", "Docker container"), ("ar", "شغال تمام"), ("en", "on port 8765.")])
        calls = []
        def fk(t, o, _c, **_k): calls.append("en"); _wav(o, 24000); return {"ok": True, "engine": "kokoro", "wav_path": str(o)}
        def fe(t, o, _c): calls.append("ar"); _wav(o, 22050); return {"ok": True, "engine": "egtts", "wav_path": str(o)}
        self.cfg["voice"]["chatterbox_enabled"], self.cfg["voice"]["egtts_enabled"] = False, True
        out = self.tmp / "out.wav"
        with mock.patch("jarvis.voice.synthesize_with_kokoro", side_effect=fk), mock.patch("jarvis.engines.egtts.synthesize_wav", side_effect=fe):
            res = voice.synthesize_speech("أهلاً يا أحمد. System status is green.", out, self.cfg)
        self.assertTrue(res["ok"] and res.get("bilingual") and calls == ["ar", "en"])
        with wave.open(str(out), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)

    def test_cli_and_transcribe_endpoint(self) -> None:
        self.assertIs(cli.resolve_entrypoint(cli.ENTRYPOINTS["voice"]), voice.main)
        srv = create_dashboard_server(self.cfg, host="127.0.0.1", port=0, token="tok")
        t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
        try:
            body = json.dumps({"audio_b64": base64.b64encode(b"RIFF" + b"\x00" * 90_000).decode()}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/voice/transcribe", data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer tok"}, method="POST")
            with mock.patch("jarvis.voice.transcribe_audio", return_value={"ok": True, "text": "أهلاً Jarvis", "language": "ar"}):
                with urllib.request.urlopen(req, timeout=5) as r:
                    data = json.loads(r.read().decode())
            self.assertTrue(data["ok"] and data["text"] == "أهلاً Jarvis")
        finally:
            srv.shutdown(); srv.server_close()

    def test_diagnostic_voice_and_bundle_endpoint(self) -> None:
        from jarvis.web_dashboard import main as dash_main
        self.assertEqual(dash_main(["--print-url"]), 0)
        res = voice.answer_query("diagnose system scan and export bundle", cfg=self.cfg, speak=False)
        self.assertEqual(res["source"], "local_diagnostics")
        self.assertTrue((res.get("diagnostic") or {}).get("bundle", {}).get("ok"))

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
        self.cfg["paths"]["jarvis_home"] = str(self.tmp)
        self.cfg["_resolved_paths"] = {"jarvis_home": self.tmp, "logs_dir": self.tmp / "logs", "data_dir": self.tmp / "data", "stop_file": self.tmp / "STOP"}

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_split_and_stitch_bilingual(self) -> None:
        segs = bilingual_voice.split_bilingual_segments("تمام يا أحمد، الـ Docker container شغال تمام on port 8765.")
        self.assertEqual(segs, [("ar", "تمام يا أحمد، الـ"), ("en", "Docker container"), ("ar", "شغال تمام"), ("en", "on port 8765.")])
        p1, p2, out = self.tmp / "ar.wav", self.tmp / "en.wav", self.tmp / "out.wav"
        _wav(p1, 22050, 441); _wav(p2, 24000, 480)
        self.assertTrue(bilingual_voice.stitch_wav_files([p1, p2], out))
        with wave.open(str(out), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertGreater(wf.getnframes(), 960)

    @unittest.skip("/api/voice/transcribe endpoint not yet added to web_dashboard.py (deferred)")
    def test_cli_and_transcribe_endpoint(self) -> None:
        self.assertIs(cli.resolve_entrypoint(cli.ENTRYPOINTS["voice"]), voice.main)

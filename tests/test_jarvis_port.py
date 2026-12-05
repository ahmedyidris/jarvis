"""Tests for skills loader, voice router, egtts Arabic engine, and microphone --voice mode."""

from __future__ import annotations

from array import array
import copy
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from jarvis.config import load_config
from jarvis.engines import egtts as egtts_engine
from jarvis.skills import list_skills, load_skill, parse_frontmatter
from jarvis.voice import (
    main as voice_main,
    record_voice_turn,
    run_voice_loop,
    synthesize_speech,
)
from jarvis.voice_router import load_voice_manifest, resolve_route, resolve_voice


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


class JarvisPortTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_port_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_skills_list_and_load_on_demand(self) -> None:
        # Real copied skills under ~/jarvis/skills
        repo_cfg = load_config()
        real_skills = list_skills(cfg=repo_cfg)
        self.assertGreaterEqual(len(real_skills), 16)
        self.assertTrue(all(item["name"] and item["description"] for item in real_skills))
        loaded_text = load_skill("brandkit", cfg=repo_cfg)
        self.assertIn("BRANDKIT IMAGE GENERATION SKILL", loaded_text)

        # Custom temp skill directory with frontmatter + missing skill handling
        custom_dir = self.tmp / "skills" / "demo-skill"
        custom_dir.mkdir(parents=True)
        (custom_dir / "SKILL.md").write_text(
            "---\nname: demo-custom\ndescription: \"Test skill loader\"\n---\n\n# Demo Body\nUse carefully.\n",
            encoding="utf-8",
        )
        items = list_skills(cfg=self.cfg)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["name"], "demo-custom")
        self.assertEqual(items[0]["description"], "Test skill loader")

        meta, body = parse_frontmatter(load_skill("demo-custom", cfg=self.cfg))
        self.assertEqual(meta["name"], "demo-custom")
        self.assertIn("# Demo Body", body)

        with self.assertRaises(FileNotFoundError):
            load_skill("nonexistent-skill-xyz", cfg=self.cfg)

    def test_voice_router_manifest_routes_and_default_fallback(self) -> None:
        repo_cfg = load_config()
        manifest = load_voice_manifest(cfg=repo_cfg)
        self.assertIn("english", manifest.get("voices", {}))
        self.assertIn("arabic", manifest.get("voices", {}))

        # English & Arabic manifest routing by language + accent + gender
        en_us_male = resolve_voice("english", "us", "male", manifest=manifest, cfg=repo_cfg)
        self.assertTrue(en_us_male["matched"])
        self.assertEqual(en_us_male["engine"], "piper")
        self.assertEqual(en_us_male["voice"], "en-us-danny")

        en_gb_female = resolve_voice("en", "uk", "female", manifest=manifest, cfg=repo_cfg)
        self.assertTrue(en_gb_female["matched"])
        self.assertEqual(en_gb_female["engine"], "piper")
        self.assertEqual(en_gb_female["voice"], "en-gb-alba")

        ar_eg_male = resolve_voice("arabic", "egyptian", "male", manifest=manifest, cfg=repo_cfg)
        self.assertTrue(ar_eg_male["matched"])
        self.assertEqual(ar_eg_male["engine"], "coqui")
        self.assertEqual(ar_eg_male["voice"], "ar-eg-male-coqui")

        # Direct route-table equivalents from voice-router.js
        gb_route = resolve_route("en-gb", cfg=repo_cfg)
        self.assertTrue(gb_route["matched"])
        self.assertEqual(gb_route["engine"], "piper")
        self.assertEqual(gb_route["voice"], "en_GB-alba-medium")

        gulf_route = resolve_route("ar-gulf", cfg=repo_cfg)
        self.assertTrue(gulf_route["matched"])
        self.assertEqual(gulf_route["voice"], "ar-AE-emirati-female")

        with self.assertRaises(ValueError):
            resolve_route("ar-eg", strict=True, cfg=repo_cfg)

        # Unmatched inputs fall back to current default (Kokoro af_heart for default/EN, Piper kareem for AR)
        unknown = resolve_voice("klingon", "mars", "nonbinary", manifest=manifest, cfg=repo_cfg)
        self.assertFalse(unknown["matched"])
        self.assertEqual(unknown["source"], "default")
        self.assertEqual(unknown["engine"], "kokoro")
        self.assertEqual(unknown["voice"], "af_heart")

        bad_gender = resolve_voice("english", "us", "robot", manifest=manifest, cfg=repo_cfg)
        self.assertFalse(bad_gender["matched"])
        self.assertEqual(bad_gender["engine"], "kokoro")

        unknown_ar = resolve_voice("ar", "atlantis", "female", manifest=manifest, cfg=repo_cfg)
        self.assertFalse(unknown_ar["matched"])
        self.assertEqual(unknown_ar["engine"], "piper")
        self.assertEqual(unknown_ar["voice"], "ar_JO-kareem-medium")

    def test_egtts_arabic_only_and_missing_model_fallback_chain(self) -> None:
        # Importing egtts must stay lazy and not pull torch/TTS at import time
        self.assertFalse(egtts_engine.is_loaded())
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "missing_kokoro.onnx")
        self.cfg["voice"]["egtts_model_dir"] = str(self.tmp / "missing_egtts_dir")
        self.cfg["voice"]["egtts_reference_audio"] = str(self.tmp / "missing_ref.wav")

        # Direct call returns cleanly without raising when model is missing
        self.assertIsNone(egtts_engine.synthesize("اهلا يا احمد", self.cfg))
        direct = egtts_engine.synthesize_wav("اهلا يا احمد", self.tmp / "eg_missing.wav", self.cfg)
        self.assertFalse(direct["ok"])
        self.assertEqual(direct["engine"], "egtts")

        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"amy")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        (voices_dir / "ar_JO-kareem-medium.onnx").write_bytes(b"kareem")
        (voices_dir / "ar_JO-kareem-medium.onnx.json").write_text("{}", encoding="utf-8")
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)

        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        def fake_piper_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        # Missing egtts model continues cleanly to Piper Arabic, then to plain text if Piper is absent
        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            ar_fallback = synthesize_speech(
                "اهلا يا احمد",
                self.tmp / "ar_piper.wav",
                self.cfg,
                subprocess_run=fake_piper_run,
            )
        self.assertTrue(ar_fallback["ok"])
        self.assertEqual(ar_fallback["engine"], "piper")
        self.assertEqual(ar_fallback["voice"], "ar_JO-kareem-medium")

        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=None):
            text_fallback = synthesize_speech("اهلا يا احمد", self.tmp / "ar_text.wav", self.cfg)
        self.assertFalse(text_fallback["ok"])
        self.assertEqual(text_fallback["engine"], "text_only")

        # When mocked egtts succeeds, it is used for Arabic ONLY, never for English
        def fake_egtts_wav(text: str, out_path: Path, cfg=None, **kwargs):
            out_path.write_bytes(b"RIFF" + b"\x00" * 64)
            return {"ok": True, "engine": "egtts", "voice": "egtts-ahmed-ar", "wav_path": str(out_path)}

        with mock.patch("jarvis.engines.egtts.synthesize_wav", side_effect=fake_egtts_wav) as eg_mock:
            en_res = synthesize_speech(
                "Hello in English",
                self.tmp / "en_skip_egtts.wav",
                self.cfg,
                subprocess_run=fake_piper_run,
            )
            with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
                ar_res = synthesize_speech(
                    "اهلا بك",
                    self.tmp / "ar_hit_egtts.wav",
                    self.cfg,
                    subprocess_run=fake_piper_run,
                )
        self.assertEqual(eg_mock.call_count, 1)
        self.assertEqual(ar_res["engine"], "egtts")
        self.assertNotEqual(en_res["engine"], "egtts")

    def test_microphone_record_silence_keypress_and_voice_loop_mode(self) -> None:
        # 1) record_voice_turn stops automatically after trailing silence and writes valid WAV
        speech_chunk = array("h", [2500] * 1600).tobytes()  # 0.1s @ 16kHz
        silence_chunk = array("h", [0] * 1600).tobytes()
        pcm_stream = io.BytesIO((speech_chunk * 2) + (silence_chunk * 6))
        fake_proc = mock.MagicMock(stdout=pcm_stream, stderr=io.BytesIO(b""))

        rec_wav = self.tmp / "mic_silence.wav"
        with mock.patch("shutil.which", return_value="/usr/bin/arecord"):
            rec = record_voice_turn(
                rec_wav,
                self.cfg,
                silence_threshold=300.0,
                silence_seconds=0.3,
                max_seconds=2.0,
                popen_fn=lambda *a, **kw: fake_proc,
                keypress_fn=lambda: False,
                output_fn=lambda _msg: None,
            )
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["stopped_by"], "silence")
        self.assertTrue(rec_wav.is_file())
        self.assertGreater(rec_wav.stat().st_size, 44)

        # 2) record_voice_turn also stops immediately on keypress
        key_stream = io.BytesIO(speech_chunk * 10)
        key_proc = mock.MagicMock(stdout=key_stream, stderr=io.BytesIO(b""))
        key_checks = iter([False, True])
        rec_wav_key = self.tmp / "mic_keypress.wav"
        with mock.patch("shutil.which", return_value="/usr/bin/arecord"):
            rec_key = record_voice_turn(
                rec_wav_key,
                self.cfg,
                popen_fn=lambda *a, **kw: key_proc,
                keypress_fn=lambda: next(key_checks, True),
                output_fn=lambda _msg: None,
            )
        self.assertTrue(rec_key["ok"])
        self.assertEqual(rec_key["stopped_by"], "keypress")

        # 3) run_voice_loop(voice=True) records, transcribes, queries brain, speaks, stops on "Stop."
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "missing_kokoro.onnx")
        self.cfg["voice"]["egtts_model_dir"] = str(self.tmp / "missing_egtts")
        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"amy")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)

        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        def fake_piper_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        dummy_in = self.tmp / "turn.wav"
        dummy_in.write_bytes(b"RIFF" + b"\x00" * 64)
        stt_replies = iter(
            [
                {"ok": True, "text": "", "language": "en"},
                {"ok": True, "text": "What is my status?", "language": "en"},
                {"ok": True, "text": "Stop.", "language": "en"},
            ]
        )
        mock_brain = mock.MagicMock()
        mock_brain.chat.return_value = mock.MagicMock(
            ok=True,
            offline=False,
            model="llama-3.3-70b-versatile",
            content="All systems healthy.",
        )
        outputs: list[str] = []

        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            with mock.patch("jarvis.voice.play_audio_file", return_value={"played": True, "player": "aplay"}) as play_mock:
                turns = run_voice_loop(
                    self.cfg,
                    voice=True,
                    speak=True,
                    play=True,
                    brain=mock_brain,
                    record_fn=lambda path, _cfg: {"ok": True, "wav_path": str(dummy_in)},
                    transcribe_fn=lambda *_a, **_kw: next(stt_replies),
                    output_fn=outputs.append,
                    subprocess_run=fake_piper_run,
                )

        self.assertEqual(len(turns), 1)
        self.assertEqual(mock_brain.chat.call_count, 1)
        self.assertEqual(play_mock.call_count, 1)
        self.assertIn("All systems healthy.", turns[0]["reply"])
        self.assertTrue(any("YOU: What is my status?" in line for line in outputs))

        # 4) CLI --voice route exits cleanly when mocked microphone reports stop/unavailable, and talk.sh supports --voice
        with mock.patch("jarvis.voice.load_config", return_value=self.cfg):
            with mock.patch("jarvis.voice.record_voice_turn", return_value={"ok": False, "error": "mocked mic off"}):
                with mock.patch("builtins.print"):
                    rc = voice_main(["--voice", "--no-play"])
        self.assertEqual(rc, 0)

        talk_sh = Path(__file__).resolve().parents[1] / "talk.sh"
        self.assertIn("--voice", talk_sh.read_text(encoding="utf-8"))
        self.assertIn("--loop", talk_sh.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

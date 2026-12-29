"""Offline unit tests for Stage 5 bilingual ASR, Arabic config support, and safe voice fallbacks."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from jarvis import asr_groq, project_status, voice, voice_router
from jarvis.config import load_config


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips_root",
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


class Stage5VoicePolishTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_voice_polish_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_asr_groq_bilingual_auto_detect_arabic_config_and_wrap_metadata(self) -> None:
        vid = self.tmp / "sample.mp4"
        vid.write_bytes(b"mp4bytes")

        captured_forms: list[dict[str, str]] = []

        def fake_ff(cmd, **_kw):
            Path(cmd[-1]).write_bytes(b"fLaC" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        def fake_post(_url, *, headers=None, files=None, data=None, timeout=None):
            form_map = dict(data)
            captured_forms.append(form_map)
            resp = mock.MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "language": "ar",
                "text": "مرحبا يا جارفيس",
                "segments": [{"start": 0.0, "end": 1.5, "text": "مرحبا يا جارفيس"}],
                "words": [
                    {"word": "مرحبا", "start": 0.0, "end": 0.4},
                    {"word": "جارفيس", "start": 0.5, "end": 1.2},
                ],
            }
            return resp

        # 1) Arabic dialect tag configured in clips normalizes to "ar" and uses Arabic vocab hint if set
        ar_cfg = copy.deepcopy(self.cfg)
        ar_cfg["clips"]["expected_language"] = "ar-eg"
        ar_cfg["clips"]["asr_vocab_ar"] = "جارفيس أحمد ياسين"

        wrapped_meta: dict = {}
        wrapped_fn = asr_groq.wrap(lambda *_a, **_kw: ([], "local-unused"))
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_testkey123456789012345678901234"}):
            with mock.patch("jarvis.asr_groq.subprocess.run", side_effect=fake_ff):
                with mock.patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                    segs, used_model = wrapped_fn(vid, ar_cfg, None, has_audio=True, meta_out=wrapped_meta)

        self.assertEqual(used_model, "whisper-large-v3")
        self.assertEqual(len(segs), 1)
        self.assertEqual(captured_forms[-1].get("language"), "ar")
        self.assertEqual(captured_forms[-1].get("prompt"), "جارفيس أحمد ياسين")
        self.assertEqual(wrapped_meta["detected_language"], "ar")

        # 2) Auto-detection ("auto" / voice stt_language="auto") omits hardcoded language="en" parameter
        auto_cfg = copy.deepcopy(self.cfg)
        auto_cfg["voice"]["enabled"] = True
        auto_cfg["voice"]["stt_language"] = "auto"
        wav = self.tmp / "voice.wav"
        wav.write_bytes(b"RIFF" + b"\x00" * 128)
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_testkey123456789012345678901234"}):
            with mock.patch("jarvis.asr_groq.subprocess.run", side_effect=fake_ff):
                with mock.patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                    stt = voice.transcribe_audio(
                        wav,
                        auto_cfg,
                        ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
                    )
        self.assertTrue(stt["ok"])
        self.assertEqual(stt["language"], "ar")
        self.assertNotIn("language", captured_forms[-1])

    def test_missing_models_broken_manifest_and_missing_audio_devices_fail_gracefully(self) -> None:
        # 1) Malformed voice-manifest.json degrades cleanly without crashing
        manifest_path = self.tmp / "config" / "voice-manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("{corrupt manifest json", encoding="utf-8")
        routed = voice_router.resolve_voice("ar", "egyptian", "male", cfg=self.cfg)
        self.assertEqual(routed["engine"], "piper")
        self.assertEqual(routed["source"], "default")

        # 2) Missing Kokoro/EGTTS/Piper files degrade cleanly Kokoro -> Piper -> text_only without loading torch/Whisper
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "no_kokoro.onnx")
        self.cfg["voice"]["kokoro_voices"] = str(self.tmp / "no_voices.bin")
        self.cfg["voice"]["egtts_model_dir"] = str(self.tmp / "no_egtts")
        self.cfg["voice"]["egtts_reference_audio"] = str(self.tmp / "no_ref.wav")
        self.cfg["voice"]["piper_voices_dir"] = str(self.tmp / "empty_piper_voices")
        self.cfg["voice"]["chatterbox_enabled"] = False
        self.cfg["voice"]["strict_clone"] = False
        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=None):
            tts_ar = voice.synthesize_speech("اهلا يا احمد", self.tmp / "out_ar.wav", self.cfg, language="ar-eg")
        self.assertFalse(tts_ar["ok"])
        self.assertEqual(tts_ar["engine"], "text_only")

        # 3) Missing WAV file fails cleanly BEFORE attempting to instantiate heavy WhisperModel
        with mock.patch("faster_whisper.WhisperModel", side_effect=AssertionError("must not load WhisperModel on missing file")):
            missing_stt = voice.transcribe_audio(
                self.tmp / "does_not_exist.wav",
                self.cfg,
                ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
            )
        self.assertFalse(missing_stt["ok"])
        self.assertIn("not found", missing_stt["error"].lower())

        # 4) Missing microphone / audio playback tools fail safely without throwing
        with mock.patch("shutil.which", return_value=None):
            rec_ptt = voice.record_push_to_talk(self.tmp / "mic.wav", self.cfg)
            rec_turn = voice.record_voice_turn(self.tmp / "mic_turn.wav", self.cfg, output_fn=lambda _m: None)
            play_res = voice.play_audio_file(self.tmp / "out_ar.wav")
        self.assertFalse(rec_ptt["ok"])
        self.assertFalse(rec_turn["ok"])
        self.assertFalse(play_res["played"])

        # Voice loop exits cleanly when microphone is unavailable
        msgs: list[str] = []
        with mock.patch("shutil.which", return_value=None):
            turns = voice.run_voice_loop(self.cfg, voice=True, speak=False, play=False, output_fn=msgs.append)
        self.assertEqual(turns, [])
        self.assertTrue(any("Microphone stopped" in m for m in msgs))

    def test_status_surfaces_voice_summary_without_secrets_or_heavy_imports(self) -> None:
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "no_kokoro.onnx")
        self.cfg["voice"]["kokoro_voices"] = str(self.tmp / "no_voices.bin")
        self.cfg["voice"]["egtts_model_dir"] = str(self.tmp / "no_egtts")
        self.cfg["voice"]["egtts_reference_audio"] = str(self.tmp / "no_ref.wav")
        self.cfg["voice"]["piper_voices_dir"] = str(self.tmp / "no_piper_voices")
        self.cfg["voice"]["stt_language"] = "auto"

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_secret_voice_status_should_never_print_123"}):
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("status must not hit network")):
                with mock.patch("shutil.which", return_value=None):
                    st_headless = project_status.collect_project_status(
                        self.cfg,
                        skip_tests=True,
                        test_count_override=0,
                        meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                    )
        txt_headless = project_status.format_project_status(st_headless)
        self.assertIn("Voice: layer=off | stt=groq(auto) | tts=kokoro (ready=text_only, ar=text_only) | audio=headless/text", txt_headless)
        self.assertNotIn("gsk_secret_voice_status", txt_headless)

        # Configure Arabic Piper voice ready and voice.enabled=True -> status reports ready=piper, ar=ready
        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "ar_JO-kareem-medium.onnx").write_bytes(b"ar")
        (voices_dir / "ar_JO-kareem-medium.onnx.json").write_text("{}", encoding="utf-8")
        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.cfg["voice"]["enabled"] = True
        self.cfg["voice"]["stt_language"] = "ar"
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)

        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("status must not hit network")):
                st_ar = project_status.collect_project_status(
                    self.cfg,
                    skip_tests=True,
                    test_count_override=0,
                    meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
                )
        txt_ar = project_status.format_project_status(st_ar)
        self.assertIn("Voice: layer=on | stt=groq(ar) | tts=kokoro (ready=piper, ar=ready)", txt_ar)


if __name__ == "__main__":
    unittest.main()

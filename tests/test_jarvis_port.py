"""Tests for skills loader, voice router, egtts Arabic engine, and microphone --voice mode."""

from __future__ import annotations

from array import array
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

from jarvis.arabic_text import prepare as prepare_arabic_text
from jarvis.config import load_config
from jarvis.core import build_default_registry, execute_step, plan_goal
from jarvis.engines import egtts as egtts_engine
from jarvis.safety import KillSwitchActiveError
from jarvis.skill_file_intel import collect_file_intel
from jarvis.skill_url_watcher import check_watchers, extract_text
from jarvis.skill_weather import fetch_weather
from jarvis.skills import list_skills, load_skill, parse_frontmatter
from jarvis.voice import (
    extract_wake_command,
    is_voice_layer_enabled,
    main as voice_main,
    record_voice_turn,
    run_selftest,
    run_voice_loop,
    synthesize_speech,
    transcribe_audio,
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
        self.cfg.setdefault("voice", {})["strict_clone"] = False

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
        self.assertEqual(unknown_ar["voice"], "")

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

    def test_voice_layer_flag_default_off_groq_stt_arabic_prep_and_wake_word(self) -> None:
        # 1) Default config keeps voice layer disabled so existing behavior stays unchanged
        repo_cfg = load_config()
        self.assertFalse(is_voice_layer_enabled(repo_cfg))
        self.assertFalse(is_voice_layer_enabled(self.cfg))

        wav_bytes = b"RIFF" + b"\x00" * 128
        fake_seg = mock.MagicMock(text="Local fallback text")
        fake_info = mock.MagicMock(language="en", language_probability=0.95)
        fake_whisper = mock.MagicMock()
        fake_whisper.return_value.transcribe.return_value = ([fake_seg], fake_info)

        # When voice.enabled is False, transcribe_groq must NOT be called
        with mock.patch("jarvis.asr_groq.transcribe_groq") as groq_mock:
            with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=fake_whisper)}):
                off_res = transcribe_audio(
                    wav_bytes,
                    self.cfg,
                    ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
                )
        self.assertFalse(groq_mock.called)
        self.assertTrue(off_res["ok"])
        self.assertEqual(off_res["text"], "Local fallback text")

        # 2) When voice.enabled is True, Groq whisper-large-v3 runs via mocked requests and key lookup
        enabled_cfg = copy.deepcopy(self.cfg)
        enabled_cfg["voice"]["enabled"] = True
        enabled_cfg["voice"]["stt_provider"] = "groq"
        enabled_cfg["voice"]["groq_stt_model"] = "whisper-large-v3"
        self.assertTrue(is_voice_layer_enabled(enabled_cfg))

        captured_post = {}

        def fake_post(url, *, headers=None, files=None, data=None, timeout=None):
            captured_post["url"] = url
            captured_post["auth"] = headers.get("Authorization")
            captured_post["data"] = list(data)
            resp = mock.MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "language": "en",
                "text": "Hello from Groq voice",
                "segments": [{"start": 0.0, "end": 1.2, "text": "Hello from Groq voice"}],
                "words": [{"word": "Hello", "start": 0.0, "end": 0.4}],
            }
            return resp

        def fake_ff(cmd, **_kw):
            Path(cmd[-1]).write_bytes(b"fLaC" + b"\x00" * 32)
            return mock.MagicMock(returncode=0)

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_testsecretkey1234567890123456789012"}):
            with mock.patch("jarvis.asr_groq.subprocess.run", side_effect=fake_ff):
                with mock.patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                    groq_res = transcribe_audio(
                        wav_bytes,
                        enabled_cfg,
                        ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
                    )
        self.assertTrue(groq_res["ok"])
        self.assertEqual(groq_res["provider"], "groq")
        self.assertEqual(groq_res["model"], "whisper-large-v3")
        self.assertEqual(groq_res["text"], "Hello from Groq voice")
        self.assertIn(("model", "whisper-large-v3"), captured_post["data"])

        # 3) If Groq fails when enabled, transcribe_audio redacts secrets and falls back to faster-whisper
        with mock.patch(
            "jarvis.asr_groq.transcribe_groq",
            side_effect=RuntimeError("network error gsk_secretshouldneverleak123456"),
        ):
            with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=fake_whisper)}):
                with self.assertLogs("jarvis.voice", level="WARNING") as warn_logs:
                    fb_res = transcribe_audio(
                        wav_bytes,
                        enabled_cfg,
                        ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
                    )
        self.assertTrue(fb_res["ok"])
        self.assertEqual(fb_res["text"], "Local fallback text")
        joined_logs = "\n".join(warn_logs.output)
        self.assertNotIn("gsk_secretshouldneverleak123456", joined_logs)

        # 4) arabic_text.prepare restores Latin names and strips emojis; enabled TTS prepares Arabic text
        self.assertEqual(prepare_arabic_text("أهلا يا جارفيس 🚀 أحمد إدريس"), "أهلا يا Jarvis Ahmed Idris")
        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "ar_JO-kareem-medium.onnx").write_bytes(b"kareem")
        (voices_dir / "ar_JO-kareem-medium.onnx.json").write_text("{}", encoding="utf-8")
        enabled_cfg["voice"]["piper_voices_dir"] = str(voices_dir)
        enabled_cfg["voice"]["egtts_model_dir"] = str(self.tmp / "missing_egtts")
        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        seen_inputs = []

        def fake_piper_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            seen_inputs.append(input.decode("utf-8"))
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            ar_tts = synthesize_speech(
                "مرحبا جارفيس 🚀",
                self.tmp / "ar_prep.wav",
                enabled_cfg,
                subprocess_run=fake_piper_run,
            )
        self.assertTrue(ar_tts["ok"])
        self.assertEqual(seen_inputs[0], "مرحبا Jarvis")

        # 5) Wake word matcher + loop gating when wake_word is set
        self.assertEqual(extract_wake_command("Hey Jarvis, check weather", "hey jarvis"), (True, "check weather"))
        self.assertEqual(extract_wake_command("random background chatter", "hey jarvis"), (False, ""))

        enabled_cfg["voice"]["wake_word"] = "hey jarvis"
        enabled_cfg["voice"]["kokoro_model"] = str(self.tmp / "missing_kokoro.onnx")
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"amy")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        dummy_wav = self.tmp / "wake.wav"
        dummy_wav.write_bytes(b"RIFF" + b"\x00" * 64)
        wake_replies = iter(
            [
                {"ok": True, "text": "random noise without wake word", "language": "en"},
                {"ok": True, "text": "Hey Jarvis what is my status", "language": "en"},
                {"ok": True, "text": "stop", "language": "en"},
            ]
        )
        mock_brain = mock.MagicMock()
        mock_brain.chat.return_value = mock.MagicMock(ok=True, offline=False, model="llama", content="Status ok.")
        turns = run_voice_loop(
            enabled_cfg,
            voice=True,
            speak=False,
            play=False,
            brain=mock_brain,
            record_fn=lambda _p, _c: {"ok": True, "wav_path": str(dummy_wav)},
            transcribe_fn=lambda *_a, **_kw: next(wake_replies),
            output_fn=lambda _m: None,
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["query"], "what is my status")

    def test_voice_selftest_no_mic_required_and_error_reporting(self) -> None:
        # 1) Succeeds even when no mic/audio binary or /dev/snd exists, and never prints API keys
        with mock.patch("shutil.which", return_value=None):
            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_mustneverprint98765432101234567890"}):
                with mock.patch("jarvis.voice.load_config", return_value=self.cfg):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = voice_main(["--selftest"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertTrue(out.startswith("OK"), out)
        self.assertIn("mic_required=False", out)
        self.assertNotIn("gsk_mustneverprint", out)

        # 2) Reports exact failure when config is invalid or missing voice section
        bad_cfg = {"paths": {}}
        bad_res = run_selftest(bad_cfg)
        self.assertFalse(bad_res["ok"])
        self.assertIn("missing 'voice'", bad_res["error"])

        bad_json = self.tmp / "broken_config.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with mock.patch.dict(os.environ, {"JARVIS_CONFIG": str(bad_json)}):
            err_buf = io.StringIO()
            with mock.patch("sys.stdout", err_buf):
                bad_rc = voice_main(["--selftest"])
        self.assertEqual(bad_rc, 1)
        self.assertIn("FAILED:", err_buf.getvalue())

        # 3) Real subprocess CLI `python -m jarvis.voice --selftest` passes cleanly
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "jarvis.voice", "--selftest"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertTrue(proc.stdout.strip().startswith("OK"), proc.stdout)

    def test_ported_skills_weather_url_watcher_and_file_intel_registered(self) -> None:
        registry = build_default_registry()
        for tool_name in ("get_weather", "check_url_watchers", "scan_file_intel"):
            self.assertIsNotNone(registry.get(tool_name), f"Missing registered tool {tool_name}")

        # 1) Weather skill (mocked Open-Meteo JSON + fail-open error handling)
        def fake_geo_and_forecast(url: str):
            if "geocoding-api" in url:
                return {"results": [{"name": "Cairo", "country": "Egypt", "latitude": 30.04, "longitude": 31.24}]}
            return {
                "current": {
                    "temperature_2m": 24.5,
                    "relative_humidity_2m": 45,
                    "wind_speed_10m": 12.0,
                    "weather_code": 0,
                }
            }

        w_ok = fetch_weather("Cairo", self.cfg, get_json_fn=fake_geo_and_forecast)
        self.assertEqual(w_ok["city"], "Cairo")
        self.assertEqual(w_ok["temp_c"], 24.5)
        self.assertEqual(w_ok["condition"], "Clear sky")

        w_bad_type = fetch_weather("Cairo", self.cfg, get_json_fn=lambda _u: None)
        self.assertIn("error", w_bad_type)

        w_net_err = fetch_weather(
            "Cairo",
            self.cfg,
            get_json_fn=mock.MagicMock(side_effect=urllib.error.URLError("offline")),
        )
        self.assertIn("error", w_net_err)

        with mock.patch("jarvis.skill_weather.fetch_weather", return_value=w_ok):
            exec_w = execute_step({"tool": "get_weather", "args": {"city": "Cairo"}}, registry, self.cfg)
        self.assertTrue(exec_w["ok"])
        self.assertEqual(exec_w["output"]["city"], "Cairo")

        # 2) URL watcher skill (strips script/style, hashes, diffs, fails closed on error)
        self.assertEqual(extract_text("<html><style>x{}</style><script>bad()</script><p>v1.2.3</p></html>"), "v1.2.3")
        watchers = [{"id": "rel", "url": "https://example.com/rel", "include": r"v\d+\.\d+", "enabled": True}]
        html_v1 = "<html><script>nonce=1</script><body>v1.0.0</body></html>"
        html_v2 = "<html><script>nonce=2</script><body>v1.1.0</body></html>"

        r1 = check_watchers(self.cfg, watchers=watchers, fetch_fn=lambda _u: html_v1)
        self.assertEqual(r1["results"][0]["status"], "baseline")
        r2 = check_watchers(self.cfg, watchers=watchers, fetch_fn=lambda _u: html_v1.replace("nonce=1", "nonce=99"))
        self.assertEqual(r2["results"][0]["status"], "unchanged")
        r3 = check_watchers(self.cfg, watchers=watchers, fetch_fn=lambda _u: html_v2)
        self.assertEqual(r3["results"][0]["status"], "changed")
        self.assertEqual(r3["changed"], 1)
        self.assertTrue((self.tmp / "logs" / "url_watch_events.jsonl").is_file())

        r_err = check_watchers(
            self.cfg,
            watchers=watchers,
            fetch_fn=mock.MagicMock(side_effect=urllib.error.URLError("timeout")),
        )
        self.assertEqual(r_err["results"][0]["status"], "error")
        saved_state = json.loads((self.tmp / "data" / "url_watch_state.json").read_text(encoding="utf-8"))
        self.assertIn("rel", saved_state)

        # 3) File intelligence skill (read-only clutter & cache findings)
        for idx in range(6):
            (self.tmp / f"file_{idx}.bak").write_text("backup", encoding="utf-8")
        cache_dir = self.tmp / "fake_pip_cache"
        cache_dir.mkdir()
        (cache_dir / "wheel.bin").write_bytes(b"x" * 1024)
        intel = collect_file_intel(
            self.cfg,
            scan_root=self.tmp,
            cache_paths=[("pip cache", cache_dir)],
        )
        self.assertEqual(intel["backups"]["count"], 6)
        self.assertTrue(any("backup" in f["issue"].lower() for f in intel["findings"]))
        exec_intel = execute_step({"tool": "scan_file_intel", "args": {}}, registry, self.cfg)
        self.assertTrue(exec_intel["ok"])

        # Offline planner routes to ported skills & STOP switch halts them
        with mock.patch.dict(os.environ, {}, clear=True):
            plan = plan_goal("Check weather forecast and backup clutter", registry, self.cfg)
        planned_tools = [s["tool"] for s in plan["steps"]]
        self.assertIn("get_weather", planned_tools)
        self.assertIn("scan_file_intel", planned_tools)

        (self.tmp / "STOP").touch()
        with self.assertRaises(KillSwitchActiveError):
            fetch_weather("Cairo", self.cfg)
        with self.assertRaises(KillSwitchActiveError):
            check_watchers(self.cfg, watchers=watchers, fetch_fn=lambda _u: html_v1)
        with self.assertRaises(KillSwitchActiveError):
            collect_file_intel(self.cfg)

    def test_strict_clone_blocks_neural_and_fallback(self) -> None:
        self.cfg.setdefault("voice", {})["strict_clone"] = True
        out = self.tmp / "strict_guard.wav"

        # 1) Neural override must be rejected under strict_clone
        res_neural = synthesize_speech(
            "Hello",
            out,
            self.cfg,
            voice_override="en-US-AriaNeural",
        )
        self.assertFalse(res_neural["ok"])
        self.assertTrue(res_neural.get("strict_clone"))
        self.assertIn("Neural override rejected", str(res_neural.get("reason", "")))

        # 2) Worker failure must not fall back to Piper/Kokoro
        with mock.patch(
            "jarvis.voice.synthesize_with_chatterbox",
            return_value={"ok": False, "engine": "chatterbox", "wav_path": None, "reason": "worker down"},
        ) as cb_mock:
            res_cb = synthesize_speech("أهلاً يا أحمد", out, self.cfg)
        cb_mock.assert_called_once()
        self.assertFalse(res_cb["ok"])
        self.assertEqual(res_cb["engine"], "chatterbox")
        self.assertTrue(res_cb.get("strict_clone"))

if __name__ == "__main__":
    unittest.main()

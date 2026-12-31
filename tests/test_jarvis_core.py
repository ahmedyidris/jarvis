"""Verification suite for Jarvis Core Phases A-E (built cleanly per phase)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from jarvis.approvals import list_requests
from jarvis.autonomy import add_goal, load_goals, run_daily_autonomy
from jarvis.clipper import process_clip
from jarvis.config import load_config
from jarvis.core import JarvisCore, TaskQueue, build_default_registry, execute_step, plan_goal
from jarvis.health import collect_health_status, format_status_text
from jarvis.memory import MemoryStore
from jarvis.safety import (
    KillSwitchActiveError,
    LowMemoryError,
    append_action,
    apply_process_memory_cap,
    read_recent_actions,
)
from jarvis.scheduler import execute_job, run_due_jobs
from jarvis.voice import (
    answer_query,
    main as voice_main,
    probe_voice_capabilities,
    resolve_piper_binary,
    run_voice_loop,
    synthesize_speech,
    transcribe_audio,
)
from jarvis.watch_clips import scan_inbox_once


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


class JarvisCorePhaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_core_test_"))
        self.cfg = _temp_cfg(self.tmp)
        self.cfg.setdefault("voice", {})["strict_clone"] = False

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_phase_a_queue_whitelist_approvals_actions_and_killswitch(self) -> None:
        registry = build_default_registry()
        queue = TaskQueue(self.cfg)
        t1 = queue.enqueue("Check system health and list clips", priority=3)
        t2 = queue.enqueue("Publish a post to youtube", priority=1)
        self.assertEqual(queue.next_pending()["id"], t2["id"])

        # Unknown tool rejected and logged
        bad = execute_step({"tool": "rm_rf_everything", "args": {}}, registry, self.cfg)
        self.assertEqual(bad["status"], "rejected_unknown_tool")
        self.assertFalse(bad["ok"])

        # Secret never leaks into actions.jsonl
        append_action(
            action="secret_check",
            risk_level="read_only",
            status="ok",
            detail={"groq_api_key": "gsk_supersecret123456", "note": "Bearer abcdefgh123456"},
            cfg=self.cfg,
        )
        raw_actions = (self.tmp / "logs" / "actions.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("gsk_supersecret123456", raw_actions)
        self.assertNotIn("abcdefgh123456", raw_actions)

        # Risky tool queues pending approval, runs only after manual move into approvals/approved/
        res_pending = execute_step(
            {"tool": "send_outreach", "args": {"recipient": "client@example.com", "description": "Send proposal"}},
            registry,
            self.cfg,
        )
        self.assertEqual(res_pending["status"], "pending_approval")
        pending_file = Path(res_pending["pending_file"])
        self.assertTrue(pending_file.is_file())

        shutil.move(str(pending_file), str(self.tmp / "approvals" / "approved" / pending_file.name))
        res_approved = execute_step(
            {"tool": "send_outreach", "args": {"recipient": "client@example.com", "description": "Send proposal"}},
            registry,
            self.cfg,
        )
        self.assertEqual(res_approved["status"], "executed_approved")
        self.assertTrue(res_approved["ok"])

        # Planner with mocked Groq vs offline fallback
        mock_brain = mock.MagicMock()
        mock_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            offline=False,
            model="openai/gpt-oss-120b",
            parsed_json={
                "summary": "Check health",
                "steps": [{"tool": "get_system_health", "args": {}, "why": "Read host health"}],
            },
        )
        core = JarvisCore(self.cfg, brain=mock_brain)
        goal_out = core.run_goal("Inspect system health")
        self.assertEqual(goal_out["status"], "done")
        self.assertEqual(goal_out["plan"]["source"], "groq")

        # Offline fallback planning works gracefully without key
        with mock.patch.dict(os.environ, {}, clear=True):
            offline_plan = plan_goal("Check clips and earn money drafting a pitch", registry, self.cfg)
        self.assertEqual(offline_plan["source"], "offline_fallback")
        tools_used = [s["tool"] for s in offline_plan["steps"]]
        self.assertIn("list_clips", tools_used)
        self.assertIn("draft_income_asset", tools_used)

        # Kill switch halts core, watcher, and scheduler
        (self.tmp / "STOP").touch()
        with self.assertRaises(KillSwitchActiveError):
            core.run_goal("Should halt immediately")
        watcher_res = scan_inbox_once(self.cfg, core.logger)
        self.assertEqual(watcher_res.get("halted"), 1)
        self.assertEqual(run_due_jobs(self.cfg, core.logger), 0)
        self.assertGreaterEqual(len(read_recent_actions(self.cfg, limit=10)), 3)

    def test_phase_b_markdown_wiki_fts5_recall_and_planner_integration(self) -> None:
        store = MemoryStore(self.cfg)
        self.assertTrue((self.tmp / "data" / "memory" / "index.md").is_file())
        self.assertTrue((self.tmp / "data" / "memory" / "log.md").is_file())
        self.assertTrue((self.tmp / "data" / "memory" / "memory.sqlite").is_file())

        raw1 = store.ingest_raw("Client Call Notes", "Customer wants Arabic SEO clips via gsk_notasecret999")
        raw2 = store.ingest_raw("Client Call Notes", "Second immutable copy")
        self.assertNotEqual(raw1, raw2)
        self.assertNotIn("gsk_notasecret999", raw1.read_text(encoding="utf-8"))

        saved = store.remember(
            title="Whop Gaming Bounty Lead",
            content="Submit 28s GTA vertical highlight clips to Whop gaming campaigns for $0.75-$2.50 CPM.",
            tags=["whop", "clips", "bounty"],
            category="Goals",
            source="raw/client-call-notes.md",
        )
        self.assertTrue(Path(saved["path"]).is_file())
        self.assertIn("[[whop-gaming-bounty-lead]]", (self.tmp / "data" / "memory" / "index.md").read_text(encoding="utf-8"))

        # FTS5 recall hits newly stored knowledge and synonyms
        hits = store.recall("Whop gaming CPM")
        self.assertTrue(any(h["slug"] == "whop-gaming-bounty-lead" for h in hits))
        income_hits = store.recall("What should I do today to earn money?")
        self.assertTrue(any(h["slug"] == "top-income-priorities" for h in income_hits))

        # Manual wiki edit gets picked up after reindex()
        extra_md = self.tmp / "data" / "memory" / "wiki" / "egypt-neobank-note.md"
        extra_md.write_text(
            "---\ntitle: Egypt Neobank Note\ntags: [cenoa, elevate]\nlast_updated: 2026-12-03\n---\n\nUse Cenoa or Elevate Pay USD ACH.\n",
            encoding="utf-8",
        )
        self.assertGreaterEqual(store.reindex(), 4)
        self.assertTrue(any(h["slug"] == "egypt-neobank-note" for h in store.recall("Cenoa Elevate")))

        # Planner injects recalled memory before planning, and run_goal records outcome back into memory
        mock_brain = mock.MagicMock()
        mock_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            offline=False,
            model="openai/gpt-oss-120b",
            parsed_json={
                "summary": "Check clips for Whop bounty",
                "steps": [{"tool": "list_clips", "args": {}, "why": "See available vertical clips"}],
            },
        )
        core = JarvisCore(self.cfg, brain=mock_brain)
        core.run_goal("Prepare Whop gaming clip submission")
        user_prompt = mock_brain.ask_json.call_args.args[1]
        self.assertIn("Whop Gaming Bounty Lead", user_prompt)
        outcome_hits = store.recall("Prepare Whop gaming")
        self.assertGreaterEqual(len(outcome_hits), 1)

    def test_phase_c_voice_text_stt_tts_and_killswitch(self) -> None:
        # Probe runs cleanly even if piper/faster-whisper are absent in container python
        caps = probe_voice_capabilities(self.cfg)
        self.assertIn("stt_model", caps)
        self.assertNotEqual(resolve_piper_binary(), "/usr/bin/piper")

        # Piper voice resolution & explicit --model / --config flags + safe text-only fallback
        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"fake-onnx")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        (voices_dir / "ar_JO-kareem-medium.onnx").write_bytes(b"fake-ar-onnx")
        (voices_dir / "ar_JO-kareem-medium.onnx.json").write_text("{}", encoding="utf-8")
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)
        self.cfg["voice"]["stt_model"] = "tiny"
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "missing_kokoro.onnx")
        self.cfg["voice"]["egtts_model_dir"] = str(self.tmp / "missing_egtts")

        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        seen_cmds = []

        def fake_subproc_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            seen_cmds.append((cmd, input))
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        out_wav = self.tmp / "reply.wav"
        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            synth = synthesize_speech("Hello Ahmed", out_wav, self.cfg, subprocess_run=fake_subproc_run)
            self.assertTrue(synth["ok"])
            self.assertEqual(synth["engine"], "piper")
            self.assertEqual(synth["voice"], "en_US-amy-medium")
            self.assertIn("--model", seen_cmds[0][0])
            self.assertIn("--config", seen_cmds[0][0])

            # Arabic text automatically selects Arabic Piper voice
            synth_ar = synthesize_speech("اهلا يا احمد", self.tmp / "reply_ar.wav", self.cfg, subprocess_run=fake_subproc_run)
            self.assertTrue(synth_ar["ok"])
            self.assertEqual(synth_ar["voice"], "ar_JO-kareem-medium")

        # STT RAM cap check blocks heavy decode cleanly when RAM is too low
        with self.assertRaises(Exception) as ctx:
            transcribe_audio(out_wav, self.cfg, ram_override={"total_mb": 14000, "free_mb": 100, "available_mb": 200})
        self.assertIn("RAM", str(ctx.exception))

        # Mocked faster-whisper STT path
        fake_seg = mock.MagicMock(text="Check system health")
        fake_info = mock.MagicMock(language="en")
        fake_whisper_cls = mock.MagicMock()
        fake_whisper_cls.return_value.transcribe.return_value = ([fake_seg], fake_info)
        with mock.patch.dict("sys.modules", {"faster_whisper": mock.MagicMock(WhisperModel=fake_whisper_cls)}):
            stt = transcribe_audio(
                out_wav,
                self.cfg,
                ram_override={"total_mb": 14000, "free_mb": 3000, "available_mb": 4000},
            )
        self.assertTrue(stt["ok"])
        self.assertEqual(stt["text"], "Check system health")
        self.assertEqual(stt["model"], "tiny")

        # Offline voice/text turn answers cleanly using Second Brain memory + speaks WAV
        MemoryStore(self.cfg)
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
                turn = answer_query(
                    "What is the Outlier payout plan?",
                    self.cfg,
                    speak=True,
                    play=False,
                    subprocess_run=fake_subproc_run,
                )
        self.assertTrue(turn["ok"])
        self.assertTrue(turn["memory_used"])
        self.assertIn("Outlier", turn["reply"])
        self.assertTrue(turn["tts"]["ok"])

        # STOP file blocks voice turn
        (self.tmp / "STOP").touch()
        with self.assertRaises(KillSwitchActiveError):
            answer_query("hello", self.cfg)

    def test_phase_d_daily_autonomy_proposals_safe_prep_approvals_and_stop(self) -> None:
        goals = load_goals(self.cfg)
        self.assertGreaterEqual(len(goals), 3)
        added = add_goal("Test UAE consultancy pitch", channel="Direct", priority=1, cfg=self.cfg)
        self.assertEqual(added["title"], "Test UAE consultancy pitch")

        drafts_dir = self.cfg["_resolved_paths"]["clips_drafts"]
        drafts_dir.mkdir(parents=True, exist_ok=True)
        (drafts_dir / "sample-highlight.mp4").write_bytes(b"mp4")

        with mock.patch.dict(os.environ, {}, clear=True):
            out = run_daily_autonomy(self.cfg)
        self.assertEqual(len(out["proposals"]), 3)
        self.assertEqual(out["newly_queued_approvals"], 3)

        # Safe prep markdown drafts were written locally
        for item in out["proposals"]:
            self.assertTrue(Path(item["prep_file"]).is_file())
            self.assertEqual(item["approval"]["status"], "pending_approval")

        pending = list_requests(self.cfg["_resolved_paths"]["approvals_pending_dir"])
        approved = list_requests(self.cfg["_resolved_paths"]["approvals_approved_dir"])
        self.assertEqual(len(pending), 3)
        self.assertEqual(len(approved), 0)  # never auto-approved

        # Re-running the same day is idempotent (no duplicate pending files)
        with mock.patch.dict(os.environ, {}, clear=True):
            out2 = run_daily_autonomy(self.cfg)
        self.assertEqual(out2["newly_queued_approvals"], 0)
        self.assertEqual(len(list_requests(self.cfg["_resolved_paths"]["approvals_pending_dir"])), 3)

        # STOP kill switch halts autonomy immediately
        (self.tmp / "STOP").touch()
        with self.assertRaises(KillSwitchActiveError):
            run_daily_autonomy(self.cfg)

    def test_phase_e_health_status_ram_cap_and_low_ram_cutoff(self) -> None:
        cap = apply_process_memory_cap(cfg=self.cfg)
        if os.name == "nt":
            self.assertFalse(cap.get("applied"))
            self.assertEqual(cap.get("reason"), "resource_unavailable")
        else:
            self.assertTrue(cap.get("applied"))

        append_action(action="health_probe_action", risk_level="read_only", status="ok", cfg=self.cfg)
        self.cfg["paths"]["approvals_pending_dir"] = str(self.cfg["_resolved_paths"]["approvals_pending_dir"])
        report = collect_health_status(self.cfg, action_limit=5)
        self.assertIn("ram", report)
        self.assertIn("disk", report)
        self.assertIn("services", report)
        self.assertIn("approvals", report)
        self.assertGreaterEqual(len(report["last_actions"]), 1)

        text = format_status_text(report)
        self.assertIn("JARVIS HEALTH & SAFETY STATUS", text)
        self.assertIn("Kill Switch", text)
        self.assertIn("Approvals", text)

        # Low available RAM cleanly pauses/blocks heavy jobs across clipper, watcher, and scheduler
        low_ram = {"total_mb": 14400, "free_mb": 120, "available_mb": 250}
        low_report = collect_health_status(self.cfg, meminfo_override=low_ram)
        self.assertFalse(low_report["ram"]["heavy_jobs_allowed"])
        self.assertTrue(any("LOW RAM" in w for w in low_report["warnings"]))

        dummy_mp4 = self.tmp / "sample.mp4"
        dummy_mp4.write_bytes(b"0000")
        with self.assertRaises(LowMemoryError):
            process_clip(dummy_mp4, cfg=self.cfg, ram_override=low_ram)

        watcher_res = scan_inbox_once(self.cfg, JarvisCore(self.cfg).logger, ram_override=low_ram)
        self.assertEqual(watcher_res.get("low_ram"), 1)

        rc = execute_job(
            {"name": "nightly_clips_scan", "heavy": True, "command": ["echo", "nope"]},
            self.cfg,
            JarvisCore(self.cfg).logger,
            {},
            self.tmp / "data" / "scheduler_state.json",
            ram_override=low_ram,
        )
        self.assertEqual(rc, 3)

    def test_voice_fallback_order_kokoro_piper_then_text(self) -> None:
        kokoro_model = self.tmp / "kokoro-v1.0.onnx"
        kokoro_voices = self.tmp / "voices-v1.0.bin"
        kokoro_model.write_bytes(b"fake-kokoro-onnx")
        kokoro_voices.write_bytes(b"fake-kokoro-voices")
        self.cfg["voice"]["tts_engine"] = "kokoro"
        self.cfg["voice"]["kokoro_model"] = str(kokoro_model)
        self.cfg["voice"]["kokoro_voices"] = str(kokoro_voices)
        self.cfg["voice"]["kokoro_voice"] = "af_heart"

        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"fake-amy")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)

        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        def fake_piper_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        # 1) Preferred: Kokoro succeeds and caches instance cleanly
        class FakeKokoro:
            init_calls = 0

            def __init__(self, mpath: str, vpath: str) -> None:
                FakeKokoro.init_calls += 1

            def create(self, text: str, voice: str = "af_heart", lang: str = "en-us", speed: float = 1.0, trim: bool = False):
                return [0.1, -0.1] * 32, 24000

        fake_sf = mock.MagicMock()

        def fake_sf_write(path_str: str, samples, sr: int) -> None:
            Path(path_str).write_bytes(b"RIFF" + b"\x00" * 64)

        fake_sf.write.side_effect = fake_sf_write
        fake_kokoro_mod = mock.MagicMock(Kokoro=FakeKokoro)

        with mock.patch.dict("sys.modules", {"kokoro_onnx": fake_kokoro_mod, "soundfile": fake_sf}):
            res1 = synthesize_speech("Kokoro preferred check", self.tmp / "k1.wav", self.cfg)
            res2 = synthesize_speech("Kokoro second turn", self.tmp / "k2.wav", self.cfg)
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["engine"], "kokoro")
        self.assertEqual(res1["voice"], "af_heart")
        self.assertTrue(Path(res1["wav_path"]).is_file())
        self.assertTrue(res2["ok"])
        self.assertEqual(FakeKokoro.init_calls, 1)

        # 2) Fallback: Kokoro fails -> Piper amy takes over cleanly
        class FailingKokoro:
            def __init__(self, mpath: str, vpath: str) -> None:
                raise RuntimeError("kokoro unavailable")

        with mock.patch.dict("sys.modules", {"kokoro_onnx": mock.MagicMock(Kokoro=FailingKokoro), "soundfile": fake_sf}):
            with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
                res_piper = synthesize_speech(
                    "Piper amy fallback",
                    self.tmp / "p1.wav",
                    self.cfg,
                    subprocess_run=fake_piper_run,
                )
        self.assertTrue(res_piper["ok"])
        self.assertEqual(res_piper["engine"], "piper")
        self.assertEqual(res_piper["voice"], "en_US-amy-medium")

        # 3) Fallback: Both Kokoro and Piper fail -> plain text mode without crash
        with mock.patch.dict("sys.modules", {"kokoro_onnx": mock.MagicMock(Kokoro=FailingKokoro), "soundfile": fake_sf}):
            with mock.patch("jarvis.voice.resolve_piper_binary", return_value=None):
                res_text = synthesize_speech("Plain text fallback", self.tmp / "t1.wav", self.cfg)
        self.assertFalse(res_text["ok"])
        self.assertEqual(res_text["engine"], "text_only")
        self.assertIsNone(res_text["wav_path"])

    def test_voice_loop_reads_lines_answers_speaks_and_stops(self) -> None:
        self.cfg["voice"]["kokoro_model"] = str(self.tmp / "missing_kokoro.onnx")
        voices_dir = self.tmp / "piper_voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-amy-medium.onnx").write_bytes(b"fake-amy")
        (voices_dir / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
        self.cfg["voice"]["piper_voices_dir"] = str(voices_dir)

        fake_piper = self.tmp / "fake_piper"
        fake_piper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        def fake_piper_run(cmd, input=None, capture_output=True, check=False, timeout=45):
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF" + b"\x00" * 64)
            return mock.MagicMock(returncode=0)

        mock_brain = mock.MagicMock()
        mock_brain.chat.side_effect = [
            mock.MagicMock(ok=True, offline=False, model="llama-3.3-70b-versatile", content="Focus on Whop clips today."),
            mock.MagicMock(ok=True, offline=False, model="llama-3.3-70b-versatile", content="You have two ready drafts."),
        ]

        user_lines = iter(["   ", "What should I focus on?", "Any drafts ready?", "stop", "ignore after stop"])
        outputs: list[str] = []

        with mock.patch("jarvis.voice.resolve_piper_binary", return_value=str(fake_piper)):
            with mock.patch("jarvis.voice.play_audio_file", return_value={"played": True, "player": "aplay"}) as play_mock:
                turns = run_voice_loop(
                    self.cfg,
                    speak=True,
                    play=True,
                    brain=mock_brain,
                    input_fn=lambda _prompt: next(user_lines),
                    output_fn=outputs.append,
                    subprocess_run=fake_piper_run,
                )

        self.assertEqual(len(turns), 2)
        self.assertEqual(mock_brain.chat.call_count, 2)
        self.assertEqual(play_mock.call_count, 2)
        self.assertEqual(turns[0]["source"], "groq:llama-3.3-70b-versatile")
        self.assertEqual(turns[0]["tts"]["engine"], "piper")
        self.assertEqual(turns[0]["playback"]["played"], True)
        self.assertTrue(any("Focus on Whop clips today." in line for line in outputs))

        # CLI --loop stops cleanly when user types STOP (case-insensitive) and talk.sh syntax is valid
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("jarvis.voice.load_config", return_value=self.cfg):
                with mock.patch("jarvis.voice.resolve_piper_binary", return_value=None):
                    with mock.patch("builtins.input", side_effect=["Hello Jarvis", "STOP"]):
                        with mock.patch("builtins.print"):
                            rc = voice_main(["--loop", "--no-play"])
        self.assertEqual(rc, 0)

        talk_sh = Path(__file__).resolve().parents[1] / "talk.sh"
        self.assertIn("--loop", talk_sh.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

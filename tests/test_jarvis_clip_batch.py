"""Tests for clip batching, naming, manifest isolation, and CLI wrapper."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import logging
from jarvis.clip_batch import deterministic_clip_name, run_clip_batch
from jarvis.clipper import (
    SEGMENT_HARD_DISCARD_S,
    SEGMENT_MAX_S,
    SEGMENT_MIN_S,
    main as clipper_main,
    select_sentence_segments,
)
from jarvis.config import load_config


def _make_batch_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "clips_done": base_dir / "done",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "env_file": base_dir / "config" / ".env",
        "stop_file": base_dir / "STOP",
    }
    cfg["clips"]["min_clip_seconds"] = 1
    cfg["clips"]["default_clip_seconds"] = 2
    cfg["clips"]["max_clip_seconds"] = 5
    return cfg


def _make_tiny_mp4(dest: Path, duration: float = 2.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=navy:s=160x120:r=5:d={duration}",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono",
        "-t",
        f"{duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(dest),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed generating fixture mp4: {res.stderr}")


class ClipBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_clip_batch_test_"))
        self.cfg = _make_batch_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_deterministic_clip_name_format_and_stability(self) -> None:
        name1 = deterministic_clip_name("talk_clip", 1, 0.0, 24.5)
        name2 = deterministic_clip_name("talk_clip", 1, 0.0, 24.5)
        name_other_idx = deterministic_clip_name("talk_clip", 2, 0.0, 24.5)
        name_other_time = deterministic_clip_name("talk_clip", 1, 1.0, 24.5)

        self.assertEqual(name1, name2)
        self.assertRegex(name1, r"^talk_clip_1_[0-9a-f]{8}\.mp4$")
        self.assertNotEqual(name1, name_other_idx)
        self.assertNotEqual(name1, name_other_time)

    def test_jarvis_clips_batch_wrapper_syntax_and_exec(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        wrapper = repo_root / "jarvis-clips-batch"
        self.assertTrue(wrapper.is_file())
        self.assertTrue(wrapper.stat().st_mode & 0o111)
        res = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_batch_three_clips_middle_corrupt_moves_only_valid_to_done(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        clip1 = inbox / "01_valid.mp4"
        clip2 = inbox / "02_corrupt.mp4"
        clip3 = inbox / "03_valid.mp4"
        _make_tiny_mp4(clip1, duration=2.0)
        clip2.write_bytes(b"corrupt-not-an-mp4-header")
        _make_tiny_mp4(clip3, duration=2.0)

        def fake_transcribe(_video_path, _cfg, _logger, *, has_audio=True, meta_out=None):
            if meta_out is not None:
                meta_out.update(
                    {
                        "detected_language": "en",
                        "language_probability": 0.96,
                        "gate": "passed",
                        "skipped": False,
                    }
                )
            return ([{"start": 0.0, "end": 2.0, "text": "Hello batch clip.", "words": []}], "base")

        def fixed_window(_segments, duration, _cfg, _logger):
            return [{"start": 0.0, "end": round(duration, 2), "words": [], "text": "Hello batch clip."}]

        with patch("jarvis.clip_batch.transcribe_video", side_effect=fake_transcribe):
            manifest = run_clip_batch(
                self.cfg,
                inbox_dir=inbox,
                drafts_dir=drafts,
                done_dir=done,
                data_dir=data_dir,
                ram_override={"total_mb": 8192, "available_mb": 4096},
                segment_selector=fixed_window,
            )

        self.assertEqual(manifest["clips_seen"], 3)
        self.assertEqual(manifest["outputs_produced"], 2)
        self.assertEqual(manifest["errors"], 1)
        self.assertEqual(manifest["moved_to_done"], 2)

        draft_mp4s = sorted(p.name for p in drafts.glob("*.mp4"))
        self.assertEqual(len(draft_mp4s), 2)
        self.assertRegex(draft_mp4s[0], r"^01_valid_1_[0-9a-f]{8}\.mp4$")
        self.assertRegex(draft_mp4s[1], r"^03_valid_1_[0-9a-f]{8}\.mp4$")

        done_mp4s = sorted(p.name for p in done.glob("*.mp4"))
        self.assertEqual(done_mp4s, ["01_valid.mp4", "03_valid.mp4"])
        remaining_inbox = sorted(p.name for p in inbox.glob("*.mp4"))
        self.assertEqual(remaining_inbox, ["02_corrupt.mp4"])

        manifest_path = Path(manifest["manifest_path"])
        self.assertTrue(manifest_path.is_file())
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(loaded["entries"]), 3)
        self.assertEqual(loaded["entries"][0]["gate"], "passed")
        self.assertEqual(loaded["entries"][1]["gate"], "error")
        self.assertTrue(loaded["entries"][1]["error"])
        self.assertEqual(loaded["entries"][2]["gate"], "passed")

    def test_clipper_cli_batch_flag_delegates_to_clip_batch(self) -> None:
        with patch("jarvis.clip_batch.run_clip_batch", return_value={"clips_seen": 0}) as mock_batch:
            rc = clipper_main(["--batch"])
        self.assertEqual(rc, 0)
        mock_batch.assert_called_once_with()

    @staticmethod
    def _build_timed_sentences(sentence_specs: list[tuple[float, float, list[str]]]) -> list[dict]:
        segments = []
        for s_start, s_end, tokens in sentence_specs:
            step = (s_end - s_start) / len(tokens)
            words = []
            for idx, tok in enumerate(tokens):
                w_start = round(s_start + idx * step, 3)
                w_end = round(s_start + (idx + 0.9) * step, 3) if idx + 1 < len(tokens) else round(s_end, 3)
                words.append({"word": tok, "start": w_start, "end": w_end})
            segments.append(
                {
                    "start": round(s_start, 3),
                    "end": round(s_end, 3),
                    "text": " ".join(tokens),
                    "words": words,
                }
            )
        return segments

    def test_select_sentence_segments_lookahead_avoids_short_orphan_and_respects_bounds(self) -> None:
        log = logging.getLogger("test.segmenter")
        specs = [
            (0.0, 10.0, ["First", "sentence", "introduces", "the", "main", "topic."]),
            (10.2, 27.0, ["Second", "sentence", "expands", "on", "the", "core", "idea", "clearly."]),
            (27.2, 39.0, ["Third", "sentence", "adds", "useful", "practical", "context!"]),
            (39.2, 52.0, ["Fourth", "sentence", "wraps", "up", "the", "point", "nicely."]),
        ]
        segments = self._build_timed_sentences(specs)
        windows = select_sentence_segments(segments, 52.5, self.cfg, log)

        self.assertEqual(len(windows), 2)
        for win in windows:
            span = win["end"] - win["start"]
            self.assertGreaterEqual(span, SEGMENT_MIN_S)
            self.assertLessEqual(span, SEGMENT_MAX_S)
            self.assertTrue(win["text"].endswith((".", "!")), msg=win["text"])
            self.assertGreater(len(win["words"]), 0)

        self.assertAlmostEqual(windows[0]["start"], 0.0, places=2)
        self.assertAlmostEqual(windows[0]["end"], 27.0, places=2)
        self.assertAlmostEqual(windows[1]["start"], 27.2, places=2)
        self.assertAlmostEqual(windows[1]["end"], 52.0, places=2)

        all_words_out = [w["word"] for win in windows for w in win["words"]]
        expected_words = [tok for _, _, toks in specs for tok in toks]
        self.assertEqual(all_words_out, expected_words)

    def test_select_sentence_segments_discards_short_clips_and_short_trailing_orphan(self) -> None:
        log = logging.getLogger("test.segmenter")
        short_segs = self._build_timed_sentences([(0.0, 13.5, ["Too", "short", "to", "keep."])])
        self.assertEqual(select_sentence_segments(short_segs, 14.0, self.cfg, log), [])

        long_plus_orphan = self._build_timed_sentences(
            [
                (0.0, 38.0, [f"word{i}" for i in range(19)] + ["done."]),
                (38.2, 49.0, ["Short", "trailing", "orphan", "sentence."]),
            ]
        )
        windows = select_sentence_segments(long_plus_orphan, 49.5, self.cfg, log)
        self.assertEqual(len(windows), 1)
        span = windows[0]["end"] - windows[0]["start"]
        self.assertGreaterEqual(span, SEGMENT_HARD_DISCARD_S)
        self.assertLessEqual(span, SEGMENT_MAX_S)
        self.assertAlmostEqual(windows[0]["end"], 38.0, places=2)

    def test_run_clip_batch_wires_sentence_segmenter_by_default(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        talk = inbox / "talk_22s.mp4"
        short = inbox / "short_10s.mp4"
        _make_tiny_mp4(talk, duration=22.0)
        _make_tiny_mp4(short, duration=10.0)

        talk_segs = self._build_timed_sentences([(0.0, 21.5, ["Complete", "twenty", "one", "second", "thought."])])
        short_segs = self._build_timed_sentences([(0.0, 9.5, ["Too", "short", "clip."])])

        def fake_transcribe(video_path, _cfg, _logger, *, has_audio=True, meta_out=None):
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.92, "gate": "passed"})
            if Path(video_path).name == "talk_22s.mp4":
                return (talk_segs, "base")
            return (short_segs, "base")

        with patch("jarvis.clip_batch.transcribe_video", side_effect=fake_transcribe):
            manifest = run_clip_batch(
                self.cfg,
                inbox_dir=inbox,
                drafts_dir=drafts,
                done_dir=done,
                data_dir=data_dir,
                ram_override={"total_mb": 8192, "available_mb": 4096},
            )

        self.assertEqual(manifest["clips_seen"], 2)
        self.assertEqual(manifest["outputs_produced"], 1)
        self.assertEqual(manifest["moved_to_done"], 1)
        by_name = {Path(e["source"]).name: e for e in manifest["entries"]}
        self.assertEqual(by_name["talk_22s.mp4"]["gate"], "passed")
        self.assertEqual(by_name["talk_22s.mp4"]["segments_produced"], 1)
        self.assertEqual(by_name["short_10s.mp4"]["gate"], "no_segments")
        self.assertTrue(short.is_file())
        self.assertTrue((done / "talk_22s.mp4").is_file())


if __name__ == "__main__":
    unittest.main()

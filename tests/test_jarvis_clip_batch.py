"""Tests for clip batching, naming, manifest isolation, and CLI wrapper."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import logging
from jarvis import asr_groq, benchmark_clips
import jarvis.clip_batch as clip_batch_mod
from jarvis.captions import (
    CAPTION_MARGIN_BOTTOM_PX,
    CAPTION_MARGIN_LR_PX,
    CaptionVerificationError,
    SAFE_BOTTOM_PX,
    SAFE_TOP_PX,
    build_ass_subtitles,
    burn_captions_ass,
    compute_word_error_rate,
    extract_verification_frame,
    fit_phrase_to_two_lines,
    inspect_caption_frame_diff,
    render_window_captions,
)
from jarvis.clip_batch import deterministic_clip_name, run_clip_batch
from jarvis.clipper import (
    SEGMENT_HARD_DISCARD_S,
    SEGMENT_MAX_S,
    SEGMENT_MIN_S,
    main as clipper_main,
    select_sentence_segments,
)
from jarvis.config import load_config
from jarvis.money import list_campaigns, list_clips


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


def _make_tiny_mp4(dest: Path, duration: float = 2.0, size: str = "160x120", color: str = "navy") -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={size}:r=5:d={duration}",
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
        if os.name != "nt":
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
            return (
                [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "text": "Hello batch clip.",
                        "words": [
                            {"word": "Hello", "start": 0.2, "end": 0.9},
                            {"word": "batch.", "start": 0.9, "end": 1.8},
                        ],
                    }
                ],
                "base",
            )

        def fixed_window(segments, duration, _cfg, _logger):
            return [
                {
                    "start": 0.0,
                    "end": round(duration, 2),
                    "words": segments[0]["words"],
                    "text": "Hello batch.",
                }
            ]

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

        # Finished clips recorded in money.db with campaign_id left empty (NULL).
        db_file = data_dir / "money.db"
        self.assertTrue(db_file.is_file())
        self.assertEqual(list_campaigns(db_path=db_file), [])
        recorded = list_clips(unassigned_only=True, db_path=db_file)
        self.assertEqual(len(recorded), 2)
        self.assertTrue(all(r["campaign_id"] is None for r in recorded))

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
        self.assertGreater(by_name["talk_22s.mp4"]["caption_events"], 0)
        verify_pngs = by_name["talk_22s.mp4"]["verification_pngs"]
        self.assertEqual(len(verify_pngs), 1)
        self.assertTrue(Path(verify_pngs[0]).is_file())

    def test_build_ass_subtitles_event_count_and_safe_band(self) -> None:
        words = [
            {"word": "First", "start": 0.0, "end": 0.4},
            {"word": "phrase", "start": 0.4, "end": 0.8},
            {"word": "is", "start": 0.8, "end": 1.1},
            {"word": "short.", "start": 1.1, "end": 1.5},
            {"word": "Second", "start": 1.7, "end": 2.1},
            {"word": "phrase", "start": 2.1, "end": 2.5},
            {"word": "stays", "start": 2.5, "end": 2.8},
            {"word": "centered.", "start": 2.8, "end": 3.2},
        ]
        ass_text, count = build_ass_subtitles(words, 0.0, 3.5)
        self.assertEqual(count, 2)
        dialogue_rows = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
        self.assertEqual(len(dialogue_rows), 2)
        self.assertIn("PlayResX: 720", ass_text)
        self.assertIn("PlayResY: 1280", ass_text)
        self.assertIn("DejaVu Sans", ass_text)
        self.assertIn("WrapStyle: 0", ass_text)
        self.assertNotIn("WrapStyle: 2", ass_text)
        expected_margins = f",{CAPTION_MARGIN_LR_PX},{CAPTION_MARGIN_LR_PX},{CAPTION_MARGIN_BOTTOM_PX},"
        self.assertIn(f",2{expected_margins}1", ass_text)
        self.assertTrue(all(expected_margins in row for row in dialogue_rows), dialogue_rows)

    def test_frame_diff_check_blank_bright_unsafe_and_valid(self) -> None:
        log = logging.getLogger("test.captions")
        navy_mp4 = self.tmp / "navy_720.mp4"
        white_mp4 = self.tmp / "white_720.mp4"
        _make_tiny_mp4(navy_mp4, duration=3.0, size="720x1280", color="black")
        _make_tiny_mp4(white_mp4, duration=3.0, size="720x1280", color="white")

        # 1) Blank frame (no burn -> zero diff ink) fails
        black_before = extract_verification_frame(navy_mp4, self.tmp / "black_before.png", timestamp_s=1.4)
        black_after = extract_verification_frame(navy_mp4, self.tmp / "black_after.png", timestamp_s=1.4)
        blank_res = inspect_caption_frame_diff(black_before, black_after)
        self.assertFalse(blank_res["passed"])
        self.assertIn("insufficient ink", blank_res["failure_reason"].lower())

        # 2) Bright white background on its own (no captions burned) fails; white background WITH caption passes
        white_before = extract_verification_frame(white_mp4, self.tmp / "white_before.png", timestamp_s=1.4)
        white_after = extract_verification_frame(white_mp4, self.tmp / "white_after.png", timestamp_s=1.4)
        white_res = inspect_caption_frame_diff(white_before, white_after)
        self.assertFalse(white_res["passed"])
        self.assertEqual(white_res["safe_band_ink_px"], 0)
        white_captioned = self.tmp / "white_captioned.mp4"
        shutil.copy2(white_mp4, white_captioned)
        white_cap_res = render_window_captions(
            white_captioned,
            {
                "start": 0.0,
                "end": 3.0,
                "words": [{"word": "CLEAR", "start": 0.2, "end": 1.2}, {"word": "INK.", "start": 1.2, "end": 2.6}],
            },
            self.cfg,
            log,
        )
        self.assertTrue(white_cap_res["passed"])
        self.assertGreaterEqual(white_cap_res["frame_check"]["safe_band_ink_px"], 40)

        # 3) Caption burned outside vertical safe zone (y=30 <= 128) fails
        unsafe_mp4 = self.tmp / "unsafe_top.mp4"
        shutil.copy2(navy_mp4, unsafe_mp4)
        unsafe_ass = "\n".join(
            [
                "[Script Info]",
                "ScriptType: v4.00+",
                "PlayResX: 720",
                "PlayResY: 1280",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Default,DejaVu Sans,44,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,8,40,40,20,1",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                r"Dialogue: 0,0:00:00.20,0:00:02.70,Default,,0,0,0,,{\an8\pos(360,30)}TOP UNSAFE CAPTION",
                "",
            ]
        )
        burn_captions_ass(unsafe_mp4, unsafe_ass, self.cfg, log)
        unsafe_after = extract_verification_frame(unsafe_mp4, self.tmp / "unsafe_after.png", timestamp_s=1.4)
        unsafe_res = inspect_caption_frame_diff(black_before, unsafe_after)
        self.assertFalse(unsafe_res["passed"])
        self.assertGreater(unsafe_res["top_band_ink_px"], 0)
        self.assertIn("outside vertical safe zone", unsafe_res["failure_reason"].lower())

        # 4) Caption ink reaching within 8px of horizontal edge fails
        wide_mp4 = self.tmp / "wide_edge.mp4"
        shutil.copy2(navy_mp4, wide_mp4)
        wide_ass = unsafe_ass.replace(r"{\an8\pos(360,30)}TOP UNSAFE CAPTION", r"{\an5\pos(360,640)}WWWWWWWWWWWWWWWWWWWWWW")
        burn_captions_ass(wide_mp4, wide_ass, self.cfg, log)
        wide_after = extract_verification_frame(wide_mp4, self.tmp / "wide_after.png", timestamp_s=1.4)
        wide_res = inspect_caption_frame_diff(black_before, wide_after)
        self.assertFalse(wide_res["passed"])
        self.assertIn("horizontal edge", wide_res["failure_reason"].lower())

        # 5) Valid centered caption passes render_window_captions cleanly
        valid_mp4 = self.tmp / "valid_720.mp4"
        _make_tiny_mp4(valid_mp4, duration=3.0, size="720x1280", color="navy")
        win = {
            "start": 0.0,
            "end": 3.0,
            "words": [
                {"word": "SAFE", "start": 0.2, "end": 1.2},
                {"word": "CAPTION.", "start": 1.2, "end": 2.6},
            ],
        }
        render_res = render_window_captions(valid_mp4, win, self.cfg, log)
        self.assertTrue(render_res["passed"])
        self.assertTrue(Path(render_res["verification_png"]).is_file())
        fc = render_res["frame_check"]
        self.assertEqual(fc["top_band_ink_px"], 0)
        self.assertEqual(fc["bottom_band_ink_px"], 0)
        self.assertGreaterEqual(fc["safe_band_ink_px"], 40)
        self.assertGreaterEqual(fc["left_margin_px"], 8)
        self.assertGreaterEqual(fc["right_margin_px"], 8)

    def test_run_clip_batch_frame_check_failure_leaves_no_draft_output(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        bad_cap_clip = inbox / "unburned_fail.mp4"
        _make_tiny_mp4(bad_cap_clip, duration=2.0)

        words = [
            {"word": "Never", "start": 0.2, "end": 0.8},
            {"word": "appears.", "start": 0.8, "end": 1.6},
        ]

        def fake_transcribe(_video_path, _cfg, _logger, *, has_audio=True, meta_out=None):
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.95, "gate": "passed"})
            return ([{"start": 0.0, "end": 2.0, "text": "Never appears.", "words": words}], "base")

        def fixed_window(_segments, duration, _cfg, _logger):
            return [{"start": 0.0, "end": round(duration, 2), "words": words, "text": "Never appears."}]

        # Force burn_captions_ass to leave frames unchanged (including control pass) so diff check rejects the unburned frame.
        def noop_burn(vp, *_args, output_path=None, **_kwargs):
            dest = Path(output_path or vp)
            if output_path is not None and dest != Path(vp):
                shutil.copy2(vp, dest)
            return dest

        with patch("jarvis.clip_batch.transcribe_video", side_effect=fake_transcribe):
            with patch("jarvis.captions.burn_captions_ass", side_effect=noop_burn):
                manifest = run_clip_batch(
                    self.cfg,
                    inbox_dir=inbox,
                    drafts_dir=drafts,
                    done_dir=done,
                    data_dir=data_dir,
                    ram_override={"total_mb": 8192, "available_mb": 4096},
                    segment_selector=fixed_window,
                )

        self.assertEqual(manifest["outputs_produced"], 0)
        self.assertEqual(manifest["errors"], 1)
        self.assertEqual(manifest["moved_to_done"], 0)
        self.assertEqual(list(drafts.glob("*")), [])
        self.assertEqual(list(done.glob("*")), [])
        self.assertTrue(bad_cap_clip.is_file())
        self.assertEqual(manifest["entries"][0]["gate"], "failed")
        self.assertIn("insufficient ink", manifest["entries"][0]["error"].lower())

    def test_compute_word_error_rate_normalization_and_distance(self) -> None:
        self.assertEqual(
            compute_word_error_rate("Hello, world! Today.", "hello world today"),
            0.0,
        )
        self.assertEqual(compute_word_error_rate("one two three four", "one two nine four"), 0.25)
        self.assertEqual(compute_word_error_rate("", ""), 0.0)

    def test_ten_real_phrases_fit_two_lines_within_40px_margins(self) -> None:
        log = logging.getLogger("test.captions.fit")
        phrases = [
            "What most people never understand",
            "WHY WOULD ANYONE WATCH THIS NOW",
            "MOM WANTS MORE MONEY MONTHLY NOW",
            "This is the part nobody tells you",
            "I tried it for thirty days",
            "Here is what happened next",
            "Nobody expected this to work",
            "The first attempt failed completely",
            "Watch what happens at the end",
            "This changed everything for me",
        ]

        # 1) Static fitter guarantees <=2 lines & no character-count truncation
        for phrase in phrases:
            lines, fs = fit_phrase_to_two_lines(phrase, width=720, margin_px=CAPTION_MARGIN_LR_PX)
            self.assertGreaterEqual(len(lines), 1)
            self.assertLessEqual(len(lines), 2, msg=f"Phrase wrapped to >2 lines: {lines}")
            self.assertEqual(" ".join(lines), phrase)
            self.assertGreaterEqual(fs, 24)

        # 2) Build a single 5s clip holding all 10 phrases cleanly (0.5s each), burn once, inspect every frame's ink
        words: list[dict] = []
        for idx, phrase in enumerate(phrases):
            t0 = idx * 0.5
            tokens = phrase.split()
            step = 0.44 / len(tokens)
            for w_idx, tok in enumerate(tokens):
                # End last token of phrase with period boundary or flush naturally via 0.5s buckets?
                # Build separate Dialogue events per phrase using sentence-like end punctuation OR direct helper test.
                tok_text = tok if w_idx + 1 < len(tokens) else f"{tok}"
                words.append({"word": tok_text, "start": round(t0 + w_idx * step, 3), "end": round(t0 + (w_idx + 0.9) * step, 3)})

        base_mp4 = self.tmp / "fit_ten_base.mp4"
        _make_tiny_mp4(base_mp4, duration=len(phrases) * 0.5, size="720x1280", color="navy")
        before_png = extract_verification_frame(base_mp4, self.tmp / "fit_before.png", timestamp_s=0.25)

        # Build ASS with one phrase per 0.5s slot explicitly via build_ass_subtitles (one phrase per window call)
        slot_mp4 = self.tmp / "fit_ten_burned.mp4"
        shutil.copy2(base_mp4, slot_mp4)
        all_header: str | None = None
        all_dialogues: list[str] = []
        for idx, phrase in enumerate(phrases):
            t0 = idx * 0.5
            p_words = [
                {"word": tok, "start": round(t0 + w_idx * (0.44 / len(phrase.split())), 3), "end": round(t0 + (w_idx + 0.9) * (0.44 / len(phrase.split())), 3)}
                for w_idx, tok in enumerate(phrase.split())
            ]
            # Use max_words >= len(tokens) default (7/phrase here max 7 words in "This is the part nobody tells you")
            slot_ass, cnt = build_ass_subtitles(p_words, t0, t0 + 0.5, words_per_phrase=8)
            self.assertEqual(cnt, 1, msg=f"Expected 1 subtitle event for phrase {phrase!r}, got {cnt}")
            lines = slot_ass.splitlines()
            if all_header is None:
                ev_idx = lines.index("[Events]")
                all_header = "\n".join(lines[: ev_idx + 2])
            for dl in lines:
                if dl.startswith("Dialogue:"):
                    # Offset relative Dialogue times (0:00:00.xx) to slot t0
                    parts = dl.split(",", 9)
                    h0, m0, s0 = t0 // 3600, (t0 % 3600) // 60, t0 % 60
                    t1 = t0 + 0.45
                    h1, m1, s1 = t1 // 3600, (t1 % 3600) // 60, t1 % 60
                    parts[1] = f"{int(h0)}:{int(m0):02d}:{s0:05.2f}"
                    parts[2] = f"{int(h1)}:{int(m1):02d}:{s1:05.2f}"
                    all_dialogues.append(",".join(parts))

        merged_ass = f"{all_header}\n" + "\n".join(all_dialogues) + "\n"
        burn_captions_ass(slot_mp4, merged_ass, self.cfg, log)

        for idx, phrase in enumerate(phrases):
            after_png = extract_verification_frame(slot_mp4, self.tmp / f"fit_after_{idx}.png", timestamp_s=idx * 0.5 + 0.22)
            diff_res = inspect_caption_frame_diff(
                before_png,
                after_png,
                min_side_edge_px=CAPTION_MARGIN_LR_PX,
            )
            self.assertTrue(diff_res["passed"], msg=f"Phrase {phrase!r} failed margin check: {diff_res}")
            self.assertGreaterEqual(diff_res["left_margin_px"], CAPTION_MARGIN_LR_PX, msg=f"{phrase!r}: {diff_res}")
            self.assertGreaterEqual(diff_res["right_margin_px"], CAPTION_MARGIN_LR_PX, msg=f"{phrase!r}: {diff_res}")
            self.assertEqual(diff_res["top_band_ink_px"], 0)
            self.assertEqual(diff_res["bottom_band_ink_px"], 0)
            self.assertGreaterEqual(diff_res["safe_band_ink_px"], 40)

    def test_no_faster_whisper_or_model_load_failure_is_failed_with_reason(self) -> None:
        # 1) Groq-first succeeds without faster_whisper installed
        groq_root = self.tmp / "groq_first"
        groq_cfg = _make_batch_cfg(groq_root)
        g_inbox = groq_cfg["_resolved_paths"]["clips_inbox"]
        g_drafts = groq_cfg["_resolved_paths"]["clips_drafts"]
        g_done = groq_cfg["_resolved_paths"]["clips_done"]
        g_data = groq_cfg["_resolved_paths"]["data_dir"]
        g_inbox.mkdir(parents=True, exist_ok=True)
        g_clip = g_inbox / "groq_ok.mp4"
        _make_tiny_mp4(g_clip, duration=2.0)

        groq_words = [{"word": "Groq", "start": 0.2, "end": 0.9}, {"word": "works.", "start": 0.9, "end": 1.7}]
        groq_segs = [{"start": 0.0, "end": 2.0, "text": "Groq works.", "words": groq_words}]
        raw_tv = getattr(clip_batch_mod.transcribe_video, "__wrapped__", clip_batch_mod.transcribe_video)
        with patch("jarvis.clip_batch.transcribe_video", asr_groq.wrap(raw_tv)):
            with patch("jarvis.asr_groq.transcribe_groq", return_value=(groq_segs, "whisper-large-v3")):
                with patch.dict("sys.modules", {"faster_whisper": None}):
                    manifest_groq = run_clip_batch(
                        groq_cfg,
                        inbox_dir=g_inbox,
                        drafts_dir=g_drafts,
                        done_dir=g_done,
                        data_dir=g_data,
                        ram_override={"total_mb": 8192, "available_mb": 4096},
                        segment_selector=lambda _s, dur, _c, _l: [{"start": 0.0, "end": round(dur, 2), "words": groq_words, "text": "Groq works."}],
                    )
        self.assertEqual(manifest_groq["outputs_produced"], 1)
        self.assertEqual(manifest_groq["errors"], 0)
        self.assertEqual(manifest_groq["entries"][0]["gate"], "passed")
        self.assertEqual(manifest_groq["entries"][0]["whisper_model"], "whisper-large-v3")

        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)
        clip = inbox / "sample.mp4"
        _make_tiny_mp4(clip, duration=2.0)

        # 2) Groq fails + missing faster_whisper (ImportError) -> gate="failed" with reason, no uncaptioned output
        with patch("jarvis.clip_batch.transcribe_video", asr_groq.wrap(raw_tv)):
            with patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with patch.dict("sys.modules", {"faster_whisper": None}):
                    manifest_missing = run_clip_batch(
                        self.cfg,
                        inbox_dir=inbox,
                        drafts_dir=drafts,
                        done_dir=done,
                        data_dir=data_dir,
                        ram_override={"total_mb": 8192, "available_mb": 4096},
                    )
        self.assertEqual(manifest_missing["outputs_produced"], 0)
        self.assertEqual(manifest_missing["errors"], 1)
        self.assertEqual(manifest_missing["entries"][0]["gate"], "failed")
        self.assertIn("faster-whisper", manifest_missing["entries"][0]["error"].lower())
        self.assertEqual(list(drafts.glob("*.mp4")), [])

        # 3) Groq fails + model load throws -> gate="failed" with reason
        with patch("jarvis.clip_batch.transcribe_video", asr_groq.wrap(raw_tv)):
            with patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with patch.dict("sys.modules", {"faster_whisper": MagicMock(WhisperModel=MagicMock(side_effect=RuntimeError("boom")))}):
                    manifest_load_err = run_clip_batch(
                        self.cfg,
                        inbox_dir=inbox,
                        drafts_dir=drafts,
                        done_dir=done,
                        data_dir=data_dir,
                        ram_override={"total_mb": 8192, "available_mb": 4096},
                    )
        self.assertEqual(manifest_load_err["outputs_produced"], 0)
        self.assertEqual(manifest_load_err["entries"][0]["gate"], "failed")
        self.assertIn("boom", manifest_load_err["entries"][0]["error"].lower())
        self.assertEqual(list(drafts.glob("*.mp4")), [])

    def test_zero_words_wrong_language_and_unknown_prob_gates(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        zero_clip = inbox / "01_zero_words.mp4"
        wrong_lang_clip = inbox / "02_arabic_lang.mp4"
        unknown_prob_clip = inbox / "03_unknown_prob.mp4"
        for p in (zero_clip, wrong_lang_clip, unknown_prob_clip):
            _make_tiny_mp4(p, duration=2.0)

        class _GateFakeWhisper:
            def __init__(self, *_a, **_kw):
                pass

            def transcribe(self, path_str, **_kw):
                name = Path(path_str).name
                if name == "01_zero_words.mp4":
                    seg = MagicMock(start=0.0, end=2.0, text="No word timestamps", words=[])
                    return [seg], MagicMock(language="en", language_probability=0.95)
                if name == "02_arabic_lang.mp4":
                    w = MagicMock(word="مرحبا", start=0.2, end=1.0)
                    seg = MagicMock(start=0.0, end=2.0, text="مرحبا", words=[w])
                    return [seg], MagicMock(language="ar", language_probability=0.96)
                w = MagicMock(word="hello", start=0.2, end=1.0)
                seg = MagicMock(start=0.0, end=2.0, text="hello", words=[w])
                return [seg], MagicMock(language="en", language_probability=None)

        raw_tv = getattr(clip_batch_mod.transcribe_video, "__wrapped__", clip_batch_mod.transcribe_video)
        with patch("jarvis.clip_batch.transcribe_video", asr_groq.wrap(raw_tv)):
            with patch("jarvis.asr_groq.transcribe_groq", side_effect=RuntimeError("groq offline")):
                with patch.dict("sys.modules", {"faster_whisper": MagicMock(WhisperModel=_GateFakeWhisper)}):
                    manifest = run_clip_batch(
                        self.cfg,
                        inbox_dir=inbox,
                        drafts_dir=drafts,
                        done_dir=done,
                        data_dir=data_dir,
                        ram_override={"total_mb": 8192, "available_mb": 4096},
                    )

        self.assertEqual(manifest["outputs_produced"], 0)
        self.assertEqual(manifest["moved_to_done"], 0)
        self.assertEqual(list(drafts.glob("*.mp4")), [])

        by_name = {Path(e["source"]).name: e for e in manifest["entries"]}
        self.assertEqual(by_name["01_zero_words.mp4"]["gate"], "failed")
        self.assertIn("zero words", by_name["01_zero_words.mp4"]["error"].lower())

        self.assertEqual(by_name["02_arabic_lang.mp4"]["gate"], "language_mismatch")
        self.assertIn("ar", by_name["02_arabic_lang.mp4"]["reason"].lower())
        self.assertIn("en", by_name["02_arabic_lang.mp4"]["reason"].lower())

        self.assertEqual(by_name["03_unknown_prob.mp4"]["gate"], "skipped")
        self.assertIn("none", by_name["03_unknown_prob.mp4"]["reason"].lower())

        # Groq returning segments without word timestamps must also fail the zero-words gate.
        gzero_root = self.tmp / "groq_zero_words"
        gzero_cfg = _make_batch_cfg(gzero_root)
        gz_inbox = gzero_cfg["_resolved_paths"]["clips_inbox"]
        gz_drafts = gzero_cfg["_resolved_paths"]["clips_drafts"]
        gz_done = gzero_cfg["_resolved_paths"]["clips_done"]
        gz_data = gzero_cfg["_resolved_paths"]["data_dir"]
        gz_inbox.mkdir(parents=True, exist_ok=True)
        _make_tiny_mp4(gz_inbox / "groq_no_words.mp4", duration=2.0)
        with patch("jarvis.clip_batch.transcribe_video", asr_groq.wrap(raw_tv)):
            with patch("jarvis.asr_groq.transcribe_groq", return_value=([{"start": 0.0, "end": 2.0, "text": "No words"}], "whisper-large-v3")):
                gz_manifest = run_clip_batch(
                    gzero_cfg,
                    inbox_dir=gz_inbox,
                    drafts_dir=gz_drafts,
                    done_dir=gz_done,
                    data_dir=gz_data,
                    ram_override={"total_mb": 8192, "available_mb": 4096},
                )
        self.assertEqual(gz_manifest["outputs_produced"], 0)
        self.assertEqual(gz_manifest["entries"][0]["gate"], "failed")
        self.assertIn("zero words", gz_manifest["entries"][0]["error"].lower())

    def test_manifest_flushed_after_every_clip_survives_mid_batch_abort(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        clip1 = inbox / "01_first.mp4"
        clip2 = inbox / "02_crash.mp4"
        _make_tiny_mp4(clip1, duration=2.0)
        _make_tiny_mp4(clip2, duration=2.0)

        words = [{"word": "First", "start": 0.2, "end": 0.9}, {"word": "ok.", "start": 0.9, "end": 1.7}]

        def fake_transcribe(video_path, _cfg, _logger, *, has_audio=True, meta_out=None):
            if Path(video_path).name == "02_crash.mp4":
                raise KeyboardInterrupt("Simulated SIGKILL / power loss mid-clip")
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.95, "gate": "passed"})
            return ([{"start": 0.0, "end": 2.0, "text": "First ok.", "words": words}], "base")

        def fixed_window(_segments, duration, _cfg, _logger):
            return [{"start": 0.0, "end": round(duration, 2), "words": words, "text": "First ok."}]

        with patch("jarvis.clip_batch.transcribe_video", side_effect=fake_transcribe):
            with self.assertRaises(KeyboardInterrupt):
                run_clip_batch(
                    self.cfg,
                    inbox_dir=inbox,
                    drafts_dir=drafts,
                    done_dir=done,
                    data_dir=data_dir,
                    ram_override={"total_mb": 8192, "available_mb": 4096},
                    segment_selector=fixed_window,
                )

        latest = data_dir / "clip_batch_manifest_latest.json"
        self.assertTrue(latest.is_file())
        saved = json.loads(latest.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "running")
        self.assertEqual(saved["outputs_produced"], 1)
        self.assertEqual(saved["moved_to_done"], 1)
        self.assertEqual(len(saved["entries"]), 2)
        self.assertEqual(Path(saved["entries"][0]["source"]).name, "01_first.mp4")
        self.assertEqual(saved["entries"][0]["gate"], "passed")
        self.assertEqual(Path(saved["entries"][1]["source"]).name, "02_crash.mp4")
        self.assertEqual(saved["entries"][1]["gate"], "in_progress")

    def test_manifest_preserves_real_openable_paths_under_home_and_redacts_secrets(self) -> None:
        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)

        valid = inbox / "home_path_valid.mp4"
        secret_err = inbox / "home_path_err.mp4"
        _make_tiny_mp4(valid, duration=2.0)
        _make_tiny_mp4(secret_err, duration=2.0)

        words = [{"word": "Open", "start": 0.2, "end": 0.9}, {"word": "path.", "start": 0.9, "end": 1.6}]

        def fake_transcribe(video_path, _cfg, _logger, *, has_audio=True, meta_out=None):
            if Path(video_path).name == "home_path_err.mp4":
                raise RuntimeError(f"failed reading {video_path} with key=gsk_supersecret1234567890")
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.95, "gate": "passed"})
            return ([{"start": 0.0, "end": 2.0, "text": "Open path.", "words": words}], "base")

        def fixed_window(_segments, duration, _cfg, _logger):
            return [{"start": 0.0, "end": round(duration, 2), "words": words, "text": "Open path."}]

        # Treat self.tmp as Path.home() so redaction would have rewritten paths to <home> previously.
        with patch("pathlib.Path.home", return_value=self.tmp):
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

        saved = json.loads(Path(manifest["latest_manifest_path"]).read_text(encoding="utf-8"))
        raw_text = json.dumps(saved)
        self.assertNotIn("<home>", raw_text)
        self.assertNotIn("gsk_supersecret1234567890", raw_text)
        self.assertEqual(saved["drafts_dir"], str(drafts.resolve()))
        by_name = {Path(e["source"]).name: e for e in saved["entries"]}
        ok_entry = by_name["home_path_valid.mp4"]
        self.assertTrue(Path(ok_entry["output_paths"][0]).is_file())
        self.assertTrue(Path(ok_entry["verification_pngs"][0]).is_file())
        self.assertTrue(Path(ok_entry["moved_to"]).is_file())
        err_entry = by_name["home_path_err.mp4"]
        self.assertTrue(Path(err_entry["source"]).is_file())
        self.assertIn(str(self.tmp), err_entry["error"])

    def test_deterministic_clip_name_hashes_file_content_and_done_refuses_overwrite(self) -> None:
        dir_a = self.tmp / "content_a"
        dir_b = self.tmp / "content_b"
        dir_a.mkdir()
        dir_b.mkdir()
        file_a = dir_a / "clip.mp4"
        file_b = dir_b / "clip.mp4"
        file_a.write_bytes(b"video-content-alpha")
        file_b.write_bytes(b"video-content-beta")

        h1 = deterministic_clip_name("clip", 1, 0.0, 25.0, source_path=file_a)
        h1_repeat = deterministic_clip_name("clip", 1, 0.0, 25.0, source_path=file_a)
        h2 = deterministic_clip_name("clip", 1, 0.0, 25.0, source_path=file_b)
        self.assertEqual(h1, h1_repeat)
        self.assertNotEqual(h1, h2)

        inbox = self.cfg["_resolved_paths"]["clips_inbox"]
        drafts = self.cfg["_resolved_paths"]["clips_drafts"]
        done = self.cfg["_resolved_paths"]["clips_done"]
        data_dir = self.cfg["_resolved_paths"]["data_dir"]
        inbox.mkdir(parents=True, exist_ok=True)
        done.mkdir(parents=True, exist_ok=True)

        existing_done = done / "duplicate.mp4"
        existing_done.write_bytes(b"original-done-bytes")
        incoming = inbox / "duplicate.mp4"
        _make_tiny_mp4(incoming, duration=2.0)

        words = [{"word": "Keep", "start": 0.2, "end": 0.9}, {"word": "safe.", "start": 0.9, "end": 1.6}]

        def fake_transcribe(_vp, _cfg, _logger, *, has_audio=True, meta_out=None):
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.96, "gate": "passed"})
            return ([{"start": 0.0, "end": 2.0, "text": "Keep safe.", "words": words}], "base")

        def fixed_window(_segs, duration, _cfg, _logger):
            return [{"start": 0.0, "end": round(duration, 2), "words": words, "text": "Keep safe."}]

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

        self.assertEqual(existing_done.read_bytes(), b"original-done-bytes")
        self.assertTrue(incoming.is_file())
        self.assertEqual(manifest["moved_to_done"], 0)
        self.assertEqual(manifest["outputs_produced"], 0)
        self.assertEqual(manifest["errors"], 1)
        self.assertEqual(list(drafts.glob("*.mp4")), [])
        self.assertEqual(manifest["entries"][0]["gate"], "error")
        self.assertIn("refusing to overwrite", manifest["entries"][0]["error"].lower())

    def test_benchmark_script_generates_reproducible_markdown_doc(self) -> None:
        import wave

        doc_out = self.tmp / "BENCHMARK.md"

        def fake_synth(text: str, out_wav: Path, _cfg: dict, **_kw) -> dict:
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 16000)
            return {"ok": True, "engine": "mock_tts", "voice": "test_voice", "wav_path": str(out_wav)}

        def fake_batch(_work_dir: Path, _src_mp4: Path, _ram_override=None) -> dict:
            return {
                "video_duration_s": 1.0,
                "transcribe_seconds": 0.25,
                "batch_wall_seconds": 0.6,
                "rtf": 0.25,
                "model_used": "base",
                "detected_language": "en",
                "language_probability": 0.99,
                "gate": "passed",
                "segments_produced": 1,
                "caption_events": 2,
                "frame_checks": [
                    {
                        "passed": True,
                        "safe_band_ink_px": 5000,
                        "top_band_ink_px": 0,
                        "bottom_band_ink_px": 0,
                        "min_ink_x": 80,
                        "max_ink_x": 639,
                        "left_margin_px": 80,
                        "right_margin_px": 80,
                    }
                ],
                "peak_rss_mb": 420.5,
                "hypothesis_text": "Today we are testing the pipeline.",
                "outputs_produced": 1,
            }

        res = benchmark_clips.run_benchmark(
            output_doc=doc_out,
            synth_fn=fake_synth,
            batch_fn=fake_batch,
        )
        self.assertTrue(doc_out.is_file())
        md = doc_out.read_text(encoding="utf-8")
        self.assertIn("Benchmark Metrics", md)
        self.assertIn("Standalone peak RSS", md)
        self.assertIn("420.5 MB", md)
        self.assertIn("L=80px`, `R=80px", md)
        self.assertIn("Caveat", md)
        self.assertEqual(res["gate"], "passed")

    def test_asr_groq_vocab_hint_from_config_file_or_default(self) -> None:
        # 1) Defaults to VOCAB when no config override and no asr_vocab.txt exist under jarvis_home
        self.assertEqual(asr_groq.load_vocab(self.cfg), asr_groq.VOCAB)

        # 2) Reads ~/jarvis/asr_vocab.txt (under jarvis_home) when present, ignoring comments/blank lines
        vocab_file = self.tmp / "asr_vocab.txt"
        vocab_file.write_text("# Names\nAhmed Yasin Idris\n\nMechanical engineering, Jarvis\n", encoding="utf-8")
        self.assertEqual(asr_groq.load_vocab(self.cfg), "Ahmed Yasin Idris Mechanical engineering, Jarvis")

        # 3) Explicit config value takes precedence and is sent as the Groq prompt
        cfg_override = copy.deepcopy(self.cfg)
        cfg_override["clips"]["asr_vocab"] = "Custom Config Hint"
        self.assertEqual(asr_groq.load_vocab(cfg_override), "Custom Config Hint")

        vid = self.tmp / "vocab_test.mp4"
        _make_tiny_mp4(vid, duration=1.0)
        captured = {}

        def fake_post(_url, *, headers=None, files=None, data=None, timeout=None):
            captured["data"] = dict(data)
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "words": [{"word": "Hello", "start": 0.1, "end": 0.5}],
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hello"}],
            }
            return resp

        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_testkey12345678901234567890123456"}):
            with patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                segs, used_model = asr_groq.transcribe_groq(vid, cfg=cfg_override)
        self.assertEqual(used_model, "whisper-large-v3")
        self.assertEqual(len(segs), 1)
        self.assertEqual(captured["data"]["prompt"], "Custom Config Hint")

        # Without config override, transcribe_groq sends contents of asr_vocab.txt
        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_testkey12345678901234567890123456"}):
            with patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                asr_groq.transcribe_groq(vid, cfg=self.cfg)
        self.assertEqual(captured["data"]["prompt"], "Ahmed Yasin Idris Mechanical engineering, Jarvis")

    def test_asr_groq_preserves_inter_segment_gap_words(self) -> None:
        vid = self.tmp / "gap_words.mp4"
        _make_tiny_mp4(vid, duration=4.0)

        def fake_post(_url, *, headers=None, files=None, data=None, timeout=None):
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "words": [
                    {"word": "First", "start": 0.1, "end": 0.5},
                    {"word": "end.", "start": 1.1, "end": 1.5},
                    {"word": "Next", "start": 1.8, "end": 2.2},
                    {"word": "word.", "start": 2.3, "end": 2.8},
                ],
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": "First end."},
                    {"start": 2.0, "end": 3.0, "text": "Next word."},
                ],
            }
            return resp

        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_testkey12345678901234567890123456"}):
            with patch("jarvis.asr_groq.requests.post", side_effect=fake_post):
                segs, _ = asr_groq.transcribe_groq(vid, cfg=self.cfg)
        all_words = [w["word"] for s in segs for w in s.get("words") or []]
        self.assertEqual(all_words, ["First", "end.", "Next", "word."])


if __name__ == "__main__":
    unittest.main()

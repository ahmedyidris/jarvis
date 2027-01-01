"""Tests for campaign mode: N-clip cutting, post.txt generation, brief rules, ready/register, and queue resume."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from jarvis import campaign, clip_batch, posts as posts_mod, queue as task_queue, resilience, runner as task_runner
from jarvis.captions import CaptionVerificationError, inspect_caption_frame_diff
from jarvis.config import load_config


def _make_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["paths"]["clips_root"] = str(base_dir / "clips")
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips",
        "clips_inbox": base_dir / "clips" / "inbox",
        "clips_drafts": base_dir / "clips" / "drafts",
        "clips_done": base_dir / "clips" / "done",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "env_file": base_dir / "config" / ".env",
        "stop_file": base_dir / "STOP",
    }
    cfg["clips"]["min_clip_seconds"] = 1
    cfg["clips"]["default_clip_seconds"] = 2
    cfg["clips"]["max_clip_seconds"] = 5
    cfg["clips"]["output_width"] = 360
    cfg["clips"]["output_height"] = 640
    return cfg


def _write_temp_config(cfg: dict, dest: Path) -> Path:
    isolated = copy.deepcopy(cfg)
    isolated.pop("_resolved_paths", None)
    isolated.pop("_config_path", None)
    dest.write_text(json.dumps(isolated, indent=2, default=str), encoding="utf-8")
    return dest


def _make_tiny_mp4(dest: Path, duration: float = 6.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"Failed creating test mp4: {res.stderr}")


def _mock_transcribe_three_windows(
    _video_path: Path,
    _cfg: dict,
    _log,
    *,
    has_audio: bool = True,
    meta_out: dict | None = None,
):
    if meta_out is not None:
        meta_out.update({"detected_language": "en", "language_probability": 0.99, "gate": "passed"})
    segs = [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "My name is Ahmed Yasin Idris. We build free local tools.",
            "words": [
                {"word": "My", "start": 0.1, "end": 0.3},
                {"word": "name", "start": 0.35, "end": 0.6},
                {"word": "is", "start": 0.65, "end": 0.8},
                {"word": "Ahmed.", "start": 0.85, "end": 1.4},
            ],
        },
        {
            "start": 2.1,
            "end": 4.1,
            "text": "Every clip runs frame checks automatically. Keep shipping daily.",
            "words": [
                {"word": "Every", "start": 2.2, "end": 2.5},
                {"word": "clip", "start": 2.55, "end": 2.8},
                {"word": "checks", "start": 2.85, "end": 3.4},
                {"word": "frames.", "start": 3.45, "end": 3.9},
            ],
        },
        {
            "start": 4.2,
            "end": 6.0,
            "text": "Third window should not be cut when count is two.",
            "words": [
                {"word": "Third", "start": 4.3, "end": 4.6},
                {"word": "window", "start": 4.7, "end": 5.1},
                {"word": "extra.", "start": 5.2, "end": 5.8},
            ],
        },
    ]
    return segs, "whisper-large-v3"


def _three_windows_selector(segments, _duration, _cfg, _logger):
    return [
        {
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "words": list(seg["words"]),
            "text": str(seg["text"]),
        }
        for seg in segments
    ]


class CampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_campaign_test_"))
        self.cfg = _make_cfg(self.tmp)
        for key in ("clips_inbox", "clips_drafts", "clips_done", "logs_dir", "data_dir"):
            self.cfg["_resolved_paths"][key].mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_campaign_run_cuts_n_clips_burns_captions_and_writes_post_txt(self) -> None:
        src_video = self.tmp / "sources" / "talk.mp4"
        _make_tiny_mp4(src_video, duration=6.2)

        # Pre-create config via helper to verify default editable fields, then lower min length for 2s test fixture.
        cfg_obj, cfg_file = campaign.load_or_create_campaign_config("alpha", self.cfg)
        self.assertTrue(cfg_file.is_file())
        self.assertIn("hook", cfg_obj["caption_formula"])
        self.assertIn("call_to_action", cfg_obj["caption_formula"])
        self.assertEqual(len(cfg_obj["caption_formula"]["hashtags"]), 3)
        self.assertIn("min_clip_seconds", cfg_obj["rules"])
        self.assertIn("max_clip_seconds", cfg_obj["rules"])
        self.assertIn("banned_words", cfg_obj["rules"])
        self.assertIn("required_hashtags", cfg_obj["rules"])
        self.assertIn("required_audience_countries_note", cfg_obj["rules"])

        cfg_obj["caption_formula"]["hook"] = "Engineering breakdown:"
        cfg_obj["caption_formula"]["call_to_action"] = "Save this post for your workflow."
        cfg_obj["caption_formula"]["hashtags"] = ["#AI", "#Automation", "#Linux"]
        cfg_obj["rules"]["min_clip_seconds"] = 1.5
        cfg_obj["rules"]["max_clip_seconds"] = 5.0
        cfg_obj["rules"]["required_audience_countries_note"] = "Target audience countries: US, UK, CA"
        cfg_file.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

        with patch.object(clip_batch, "transcribe_video", side_effect=_mock_transcribe_three_windows):
            res = campaign.run_campaign(
                src_video,
                "alpha",
                count=2,
                cfg=self.cfg,
                segment_selector=_three_windows_selector,
            )

        # Original source video stays untouched.
        self.assertTrue(src_video.is_file())
        self.assertEqual(res["clips_cut"], 2)
        self.assertEqual(res["ready_count"], 2)

        camp_dir = Path(res["campaign_dir"])
        ready_dir = camp_dir / "ready"
        clips_list = camp_dir / "clips.json"
        self.assertTrue(clips_list.is_file())

        # Exactly one top-level clips list file in campaign_dir.
        top_files = [p.name for p in camp_dir.iterdir() if p.is_file()]
        self.assertEqual(top_files, ["clips.json"])

        ready_mp4s = sorted(ready_dir.rglob("*.mp4"))
        self.assertEqual(len(ready_mp4s), 2)
        for idx, clip_p in enumerate(ready_mp4s):
            verify_png = clip_p.with_suffix(".verify.png")
            self.assertTrue(verify_png.is_file(), f"Missing frame-check verify png for {clip_p}")
            post_file = clip_p.with_name("post.txt")
            self.assertTrue(post_file.is_file(), f"Missing post.txt next to {clip_p}")
            txt = post_file.read_text(encoding="utf-8")
            self.assertIn(clip_p.name, txt)
            self.assertIn("Engineering breakdown:", txt)
            self.assertIn("Save this post for your workflow.", txt)
            self.assertIn("#AI #Automation #Linux", txt)
            self.assertIn("US, UK, CA", txt)
            if idx == 0:
                self.assertIn("Hook: My name is Ahmed Yasin Idris.", txt)
                self.assertNotIn("We build free local tools.", txt)
            else:
                self.assertIn("Hook: Every clip runs frame checks automatically.", txt)
                self.assertNotIn("Keep shipping daily.", txt)

        list_data = json.loads(clips_list.read_text(encoding="utf-8"))
        self.assertEqual(list_data["status"], "completed")
        self.assertEqual(list_data["ready_count"], 2)

    def test_campaign_brief_rules_fail_loudly_and_keep_bad_clips_out_of_ready(self) -> None:
        src_video = self.tmp / "sources" / "rules_src.mp4"
        _make_tiny_mp4(src_video, duration=4.5)

        # 1) Default min_clip_seconds=15.0 rejects 2s clips loudly via CLI and keeps ready/ empty.
        cfg_file = _write_temp_config(self.cfg, self.tmp / "jarvis_cfg.json")
        env = os.environ.copy()
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

        with patch.object(clip_batch, "transcribe_video", side_effect=_mock_transcribe_three_windows):
            with self.assertRaises(campaign.CampaignRuleViolationError) as ctx:
                campaign.run_campaign(
                    src_video,
                    "too_short",
                    count=1,
                    cfg=self.cfg,
                    segment_selector=_three_windows_selector,
                    caption_renderer=lambda *_a: {"events": 1, "passed": True, "frame_check": {"passed": True}},
                )
        self.assertIn("min_clip_seconds", str(ctx.exception))
        ready_short = campaign.resolve_campaign_dir("too_short", self.cfg) / "ready"
        self.assertEqual(list(ready_short.rglob("*.mp4")), [])

        # 2) Banned words + missing required hashtag on mixed batch: passing clip goes to ready/, violating stays out.
        mixed_cfg, mixed_cfg_path = campaign.load_or_create_campaign_config("mixed", self.cfg)
        mixed_cfg["caption_formula"]["hashtags"] = ["#Engineering", "#Clips", "#Demo"]
        mixed_cfg["rules"]["min_clip_seconds"] = 1.5
        mixed_cfg["rules"]["max_clip_seconds"] = 5.0
        mixed_cfg["rules"]["banned_words"] = ["guarantee"]
        mixed_cfg["rules"]["required_hashtags"] = ["#Engineering"]
        mixed_cfg_path.write_text(json.dumps(mixed_cfg, indent=2), encoding="utf-8")

        def _mixed_transcribe(_v, _c, _l, *, has_audio=True, meta_out=None):
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.99, "gate": "passed"})
            return [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Clean engineering lesson for today.",
                    "words": [{"word": "Clean", "start": 0.1, "end": 0.5}, {"word": "lesson.", "start": 0.6, "end": 1.1}],
                },
                {
                    "start": 2.1,
                    "end": 4.1,
                    "text": "This trick is a guarantee of instant wealth.",
                    "words": [{"word": "Guarantee", "start": 2.2, "end": 2.8}, {"word": "wealth.", "start": 2.9, "end": 3.5}],
                },
            ], "whisper-large-v3"

        with patch.object(clip_batch, "transcribe_video", side_effect=_mixed_transcribe):
            with self.assertRaises(campaign.CampaignRuleViolationError) as ctx_ban:
                campaign.run_campaign(
                    src_video,
                    "mixed",
                    count=2,
                    cfg=self.cfg,
                    segment_selector=_three_windows_selector,
                    caption_renderer=lambda *_a: {"events": 1, "passed": True, "frame_check": {"passed": True}},
                )
        self.assertIn("banned word found: 'guarantee'", str(ctx_ban.exception))
        mixed_dir = campaign.resolve_campaign_dir("mixed", self.cfg)
        ready_mixed = list((mixed_dir / "ready").rglob("*.mp4"))
        rejected_mixed = list((mixed_dir / "rejected").rglob("*.mp4"))
        self.assertEqual(len(ready_mixed), 1)
        self.assertEqual(len(rejected_mixed), 1)

        # 3) Missing required hashtag fails loudly even when duration & words are clean.
        mixed_cfg["rules"]["required_hashtags"] = ["#MissingTag"]
        mixed_cfg_path.write_text(json.dumps(mixed_cfg, indent=2), encoding="utf-8")
        with patch.object(clip_batch, "transcribe_video", side_effect=_mixed_transcribe):
            with self.assertRaises(campaign.CampaignRuleViolationError) as ctx_tag:
                campaign.run_campaign(
                    src_video,
                    "mixed",
                    count=1,
                    cfg=self.cfg,
                    resume=False,
                    segment_selector=_three_windows_selector,
                    caption_renderer=lambda *_a: {"events": 1, "passed": True, "frame_check": {"passed": True}},
                )
        self.assertIn("#MissingTag", str(ctx_tag.exception))
        self.assertEqual(list((mixed_dir / "ready").rglob("*.mp4")), [])

        # 4) Frame check failure fails loudly and produces nothing in ready/.
        def _fail_frame(*_args, **_kwargs):
            raise CaptionVerificationError("Caption verification failed: blank white frame")

        mixed_cfg["rules"]["required_hashtags"] = ["#Engineering"]
        mixed_cfg_path.write_text(json.dumps(mixed_cfg, indent=2), encoding="utf-8")
        with patch.object(clip_batch, "transcribe_video", side_effect=_mixed_transcribe):
            with self.assertRaises(campaign.CampaignRuleViolationError) as ctx_frame:
                campaign.run_campaign(
                    src_video,
                    "frame_fail",
                    count=1,
                    cfg=self.cfg,
                    segment_selector=_three_windows_selector,
                    caption_renderer=_fail_frame,
                )
        self.assertIn("blank white frame", str(ctx_frame.exception).lower())
        self.assertEqual(list((campaign.resolve_campaign_dir("frame_fail", self.cfg) / "ready").rglob("*.mp4")), [])

        # Verify CLI returns non-zero loudly and writes clear error when brief rule is violated.
        err_buf_args = ["run", str(src_video), "--name", "mixed", "--count", "1", "--no-resume"]
        with patch.object(clip_batch, "transcribe_video", side_effect=_mixed_transcribe), patch.object(
            campaign, "select_sentence_segments", side_effect=_three_windows_selector
        ), patch.object(
            clip_batch,
            "render_window_captions",
            return_value={"events": 1, "passed": True, "frame_check": {"passed": True}},
        ):
            mixed_cfg["rules"]["required_hashtags"] = ["#MissingTag"]
            mixed_cfg_path.write_text(json.dumps(mixed_cfg, indent=2), encoding="utf-8")
            import io

            err_io = io.StringIO()
            with patch.object(sys, "argv", ["jarvis.campaign", *err_buf_args]), patch("sys.stderr", err_io):
                rc_fail = campaign.main(["--config", str(cfg_file), *err_buf_args])
        self.assertNotEqual(rc_fail, 0)
        self.assertIn("#MissingTag", err_io.getvalue())

    def test_campaign_register_adds_not_posted_to_posts_tracker(self) -> None:
        camp_cfg, camp_cfg_path = campaign.load_or_create_campaign_config("beta", self.cfg)
        camp_cfg["rules"]["min_clip_seconds"] = 1.5
        camp_cfg["rules"]["max_clip_seconds"] = 5.0
        camp_cfg_path.write_text(json.dumps(camp_cfg, indent=2), encoding="utf-8")

        src_video = self.tmp / "sources" / "reg_src.mp4"
        _make_tiny_mp4(src_video, duration=4.5)
        with patch.object(clip_batch, "transcribe_video", side_effect=_mock_transcribe_three_windows):
            campaign.run_campaign(
                src_video,
                "beta",
                count=2,
                cfg=self.cfg,
                segment_selector=_three_windows_selector,
                caption_renderer=lambda *_a: {"events": 1, "passed": True, "frame_check": {"passed": True}},
            )

        cfg_file = _write_temp_config(self.cfg, self.tmp / "jarvis_reg_cfg.json")
        env = os.environ.copy()
        env["JARVIS_CONFIG"] = str(cfg_file)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

        proc = subprocess.run(
            [sys.executable, "-m", "jarvis.campaign", "register", "beta", "tiktok"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Registered 2 not_posted clips", proc.stdout)

        # Running register a second time is idempotent.
        reg2 = campaign.register_campaign_clips("beta", "tiktok", cfg=self.cfg)
        self.assertEqual(reg2["registered_count"], 0)
        self.assertEqual(reg2["skipped_existing"], 2)

        listing = posts_mod.list_posts(self.cfg)
        self.assertEqual(listing["count"], 2)
        for p in listing["posts"]:
            self.assertEqual(p["status"], "not_posted")
            self.assertEqual(p["campaign"], "beta")
            self.assertEqual(p["platform"], "tiktok")
            self.assertEqual(p["url"], "")

        # Before URLs are marked, weekly_summary counts 0 posted clips.
        wk_before = posts_mod.weekly_summary(self.cfg, print_output=False)
        self.assertEqual(wk_before["posts_this_week"], 0)

        # Mark one clip posted with URL later and inspect list output.
        posts_mod.mark_posted("post_1", "https://tiktok.com/@ahmed/video/99", cfg=self.cfg)
        posts_mod.record_views("post_1", 500, cfg=self.cfg)
        wk_after = posts_mod.weekly_summary(self.cfg, print_output=False)
        self.assertEqual(wk_after["posts_this_week"], 1)
        self.assertEqual(wk_after["total_views"], 500)
        list_txt = posts_mod.format_posts_list(posts_mod.list_posts(self.cfg))
        self.assertIn("https://tiktok.com/@ahmed/video/99", list_txt)
        self.assertIn("not_posted", list_txt)

    def test_campaign_resumable_through_queue_without_repeating_finished_clips(self) -> None:
        src_folder = self.tmp / "sources_folder"
        _make_tiny_mp4(src_folder / "01_part1.mp4", duration=2.5)
        _make_tiny_mp4(src_folder / "02_part2.mp4", duration=2.5)

        camp_cfg, camp_cfg_path = campaign.load_or_create_campaign_config("resumable", self.cfg)
        camp_cfg["rules"]["min_clip_seconds"] = 1.5
        camp_cfg["rules"]["max_clip_seconds"] = 5.0
        camp_cfg_path.write_text(json.dumps(camp_cfg, indent=2), encoding="utf-8")

        def _one_clip_selector(segments, _duration, _cfg, _logger):
            return [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "words": list(segments[0]["words"]),
                    "text": str(segments[0]["text"]),
                }
            ]

        transcribe_calls_1: list[str] = []

        def _transcribe_track(video_path, _cfg, _log, *, has_audio=True, meta_out=None):
            transcribe_calls_1.append(video_path.name)
            if meta_out is not None:
                meta_out.update({"detected_language": "en", "language_probability": 0.99, "gate": "passed"})
            return [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": f"Clip from {video_path.name}. First sentence here.",
                    "words": [{"word": "Clip", "start": 0.1, "end": 0.5}, {"word": video_path.name, "start": 0.6, "end": 1.2}],
                }
            ], "whisper-large-v3"

        def _crash_on_part2(stage_path: Path, _win, _cfg, _log):
            if "02_part2" in stage_path.name:
                raise KeyboardInterrupt("Simulated sleep while processing 02_part2")
            return {"events": 1, "passed": True, "frame_check": {"passed": True}}

        with patch.object(clip_batch, "transcribe_video", side_effect=_transcribe_track):
            with self.assertRaises(KeyboardInterrupt):
                campaign.run_campaign(
                    src_folder,
                    "resumable",
                    count=2,
                    cfg=self.cfg,
                    segment_selector=_one_clip_selector,
                    caption_renderer=_crash_on_part2,
                )

        # part1 already landed in ready/, and queue holds interrupted campaign_run task!
        ready_dir = campaign.resolve_campaign_dir("resumable", self.cfg) / "ready"
        self.assertEqual(len(list(ready_dir.rglob("01_part1*.mp4"))), 1)
        self.assertEqual(len(list(ready_dir.rglob("02_part2*.mp4"))), 0)
        q_running = task_queue.list(status="running", cfg=self.cfg)
        self.assertEqual(len(q_running), 1)
        self.assertEqual(q_running[0]["checkpoint"]["kind"], "campaign_run")

        # Recover via resilience module, then resume via jarvis.runner.run_once (or run_campaign).
        rec = resilience.recover_unfinished_work(self.cfg, pid_checker=lambda _p: False, run_queued=False)
        self.assertEqual(rec["requeued_tasks"], [q_running[0]["id"]])

        # Check resume avoids repeating finished 01_part1 clip (and even cached 02_part2 transcript).
        transcribe_calls_2: list[str] = []
        render_calls_2: list[str] = []

        def _transcribe_resume(video_path, _cfg, _log, *, has_audio=True, meta_out=None):
            transcribe_calls_2.append(video_path.name)
            return _transcribe_track(video_path, _cfg, _log, has_audio=has_audio, meta_out=meta_out)

        def _render_resume(stage_path: Path, _win, _cfg, _log):
            render_calls_2.append(stage_path.name)
            return {"events": 1, "passed": True, "frame_check": {"passed": True}}

        with (
            patch.object(clip_batch, "transcribe_video", side_effect=_transcribe_resume),
            patch.object(campaign, "select_sentence_segments", side_effect=_one_clip_selector),
            patch.object(
                clip_batch,
                "render_window_captions",
                side_effect=_render_resume,
            ),
        ):
            runner_out = task_runner.run_once(self.cfg)

        self.assertIsNotNone(runner_out)
        self.assertTrue(runner_out["ok"], runner_out)
        # Crucially: 01_part1.mp4 was NOT re-transcribed or re-rendered! Only 02_part2 rendered.
        self.assertEqual(transcribe_calls_2, [])
        self.assertEqual(len(render_calls_2), 1)
        self.assertIn("02_part2", render_calls_2[0])
        ready_mp4s = sorted(ready_dir.rglob("*.mp4"))
        self.assertEqual(len(ready_mp4s), 2)
        self.assertEqual(len(task_queue.list(status="completed", cfg=self.cfg)), 1)


if __name__ == "__main__":
    unittest.main()

    def test_campaign_record_post_updates_tracker_views_and_audit(self) -> None:
        import json
        entry = posts_mod.add_post(
            str(self.tmp / "clip.mp4"),
            "tiktok",
            note="Hook: test",
            status="not_posted",
            campaign="test1",
            cfg=self.cfg,
        )
        updated = campaign.record_post_receipt(
            self.cfg,
            post_id=entry["id"],
            url="https://www.tiktok.com/@test/video/123",
            submitted_id="sub_001",
            views=42,
        )
        self.assertEqual(updated["status"], "posted")
        self.assertEqual(updated["url"], "https://www.tiktok.com/@test/video/123")
        self.assertEqual(updated["submitted_id"], "sub_001")
        self.assertEqual(updated["views"][-1]["count"], 42)
        audit_lines = (self.cfg["_resolved_paths"]["logs_dir"] / "actions.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any("campaign_record_post" in line for line in audit_lines))

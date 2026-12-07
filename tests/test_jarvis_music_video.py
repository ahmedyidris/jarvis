"""Tests for MP3 chorus cutting, silent 1080x1920 centered crop, corner/watermark frame checks, and post.txt."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import pytest

pytest.importorskip("numpy", reason="optional numpy package required for music_video tests")

from jarvis import campaign, clipper, music_video, posts as posts_mod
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
    cfg["clips"]["music_preset"] = "ultrafast"
    return cfg


def _make_synthetic_mp3_and_video(
    mp3_path: Path,
    video_path: Path,
    *,
    watermark_corner: bool = False,
    burned_text: bool = False,
) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    # Construct 32s audio track: 0-4s quiet, 4-14s loud chorus, 14-18s quiet, 18-28s loud chorus, 28-32s quiet
    audio_filter = (
        "anoisesrc=d=4:c=white:r=16000,volume=0.05[a0];"
        "sine=f=220:d=10:r=16000,volume=0.9[a1];"
        "anoisesrc=d=4:c=white:r=16000,volume=0.05[a2];"
        "sine=f=440:d=10:r=16000,volume=0.95[a3];"
        "anoisesrc=d=4:c=white:r=16000,volume=0.05[a4];"
        "[a0][a1][a2][a3][a4]concat=n=5:v=0:a=1[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-filter_complex", audio_filter, "-map", "[out]",
            "-c:a", "libmp3lame", "-b:a", "96k", str(mp3_path),
        ],
        check=True,
    )

    # Moving gradient diagonal pattern (no false static edges in clean video) + optional static corner overlay/text.
    vf = "geq=r='mod(X*3+T*90,255)':g='mod(Y*2+T*60,255)':b='mod(X+Y+T*40,255)'"
    if watermark_corner:
        # Bright crisp static logo block inside centered 9:16 top-right corner region.
        # In 320x180 centered 9:16 crop is x=[110..210], so x=182..206 sits right in top-right corner.
        vf += (
            ",drawbox=x=180:y=6:w=24:h=16:color=white:t=fill"
            ",drawbox=x=184:y=10:w=16:h=8:color=black:t=fill"
        )
    if burned_text:
        vf += ",drawtext=text='CHANNEL LOGO WATERMARK':fontcolor=white:fontsize=20:x=120:y=16:borderw=2"

    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=6:d=32",
            "-f", "lavfi", "-i", "sine=f=330:d=32",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(video_path),
        ],
        check=True,
    )


class MusicVideoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_mv_test_"))
        self.cfg = _make_cfg(self.tmp)
        for key in ("clips_inbox", "clips_drafts", "clips_done", "logs_dir", "data_dir"):
            self.cfg["_resolved_paths"][key].mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mp3_chorus_cuts_silent_1080x1920_post_txt_and_register(self) -> None:
        mp3_path = self.tmp / "src" / "track.mp3"
        vid_path = self.tmp / "src" / "mv.mp4"
        _make_synthetic_mp3_and_video(mp3_path, vid_path)

        sections = music_video.select_mp3_chorus_sections(
            mp3_path, count=2, min_seconds=6.0, max_seconds=10.0, min_gap_seconds=1.0
        )
        self.assertEqual(len(sections), 2)
        # Should align near the 2 chorus drops at ~4s and ~18s, not the quiet 0-4s start.
        self.assertTrue(2.5 <= sections[0]["start"] <= 5.5, sections[0])
        self.assertTrue(16.5 <= sections[1]["start"] <= 19.5, sections[1])

        res = music_video.run_music_video_campaign(
            vid_path,
            mp3_path,
            name="kairokid_test",
            count=2,
            min_seconds=6.0,
            max_seconds=10.0,
            cfg=self.cfg,
        )
        self.assertEqual(res["ready_count"], 2)
        self.assertEqual(res["rejected_count"], 0)

        ready_dir = Path(res["ready_dir"])
        ready_mp4s = sorted(ready_dir.rglob("*.mp4"))
        self.assertEqual(len(ready_mp4s), 2)
        for clip_p in ready_mp4s:
            info = clipper.probe_video(clip_p)
            self.assertEqual((info.width, info.height), (1080, 1920))
            self.assertFalse(info.has_audio, f"Expected silent clip with zero audio streams: {clip_p}")
            post_file = clip_p.with_name("post.txt")
            self.assertTrue(post_file.is_file())
            self.assertEqual(
                post_file.read_text(encoding="utf-8"),
                f"{clip_p.name}\n{music_video.DEFAULT_POST_SOUND_LINE}\n",
            )

        reg = campaign.register_campaign_clips("kairokid_test", "tiktok", cfg=self.cfg)
        self.assertEqual(reg["registered_count"], 2)
        self.assertEqual(posts_mod.list_posts(self.cfg)["count"], 2)

    def test_corner_watermark_or_audio_present_fails_loudly_and_stays_out_of_ready(self) -> None:
        mp3_path = self.tmp / "src2" / "track.mp3"
        bad_vid = self.tmp / "src2" / "bad_corner.mp4"
        _make_synthetic_mp3_and_video(mp3_path, bad_vid, watermark_corner=True)

        with self.assertRaises(music_video.MusicVideoVerificationError) as ctx:
            music_video.run_music_video_campaign(
                bad_vid,
                mp3_path,
                name="bad_logo",
                count=1,
                min_seconds=6.0,
                max_seconds=10.0,
                cfg=self.cfg,
            )
        self.assertIn("watermark", str(ctx.exception).lower())
        ready_dir = campaign.resolve_campaign_dir("bad_logo", self.cfg) / "ready"
        rejected_dir = campaign.resolve_campaign_dir("bad_logo", self.cfg) / "rejected"
        self.assertEqual(list(ready_dir.rglob("*.mp4")), [])
        self.assertEqual(len(list(rejected_dir.rglob("*.mp4"))), 1)

        # Also fail loudly if audio stream was not removed.
        clean_clip = self.tmp / "with_audio.mp4"
        self.cfg["clips"].update({"output_width": 1080, "output_height": 1920, "crop_mode": "center", "strip_audio": False})
        import logging

        clipper.cut_vertical_highlight(bad_vid, clean_clip, 4.0, 10.0, True, self.cfg, logging.getLogger("test_mv"))
        with self.assertRaises(music_video.MusicVideoVerificationError) as ctx_aud:
            music_video.verify_clip_frames_and_corners(
                clean_clip, min_seconds=5.0, max_seconds=8.0, require_no_audio=True
            )
        self.assertIn("audio", str(ctx_aud.exception).lower())

    def test_audio_preserved_shorts_and_blur_blank_failures(self) -> None:
        mp3_path = self.tmp / "src3" / "track.mp3"
        clean_vid = self.tmp / "src3" / "clean_mv.mp4"
        _make_synthetic_mp3_and_video(mp3_path, clean_vid)

        specs = [
            {"video": clean_vid, "start": 4.0, "end": 12.0, "caption": "Clip one for Take the Whiskey @venicesaintsofficial"},
            {"video": clean_vid, "start": 18.0, "end": 26.0, "caption": "Clip two for Take the Whiskey @venicesaintsofficial"},
        ]
        res = music_video.run_audio_preserved_shorts_batch(
            specs, name="venice_test", min_seconds=6.0, max_seconds=10.0, cfg=self.cfg
        )
        self.assertEqual(res["ready_count"], 2)
        self.assertEqual(res["rejected_count"], 0)
        # Never auto-registers or writes posts.json
        self.assertEqual(posts_mod.list_posts(self.cfg)["count"], 0)

        captions_seen = set()
        for clip_p in sorted(Path(res["ready_dir"]).rglob("*.mp4")):
            info = clipper.probe_video(clip_p)
            self.assertEqual((info.width, info.height), (1080, 1920))
            self.assertTrue(info.has_audio, "Expected untouched song audio stream")
            txt = clip_p.with_name("post.txt").read_text(encoding="utf-8").strip()
            self.assertIn("Take the Whiskey", txt)
            self.assertIn("@venicesaintsofficial", txt)
            captions_seen.add(txt)
        self.assertEqual(len(captions_seen), 2)

        # Blurry clip fails loudly and stays out of ready/
        blurry_vid = self.tmp / "src3" / "blurry.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(clean_vid), "-t", "8",
                "-vf", "gblur=sigma=8", "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "copy", str(blurry_vid),
            ],
            check=True,
        )
        with self.assertRaises(music_video.MusicVideoVerificationError) as ctx_blur:
            music_video.run_audio_preserved_shorts_batch(
                [{"video": blurry_vid, "start": 0.0, "end": 7.0, "caption": "Test caption @venicesaintsofficial"}],
                name="venice_blur",
                min_seconds=6.0,
                max_seconds=10.0,
                cfg=self.cfg,
            )
        self.assertIn("blur", str(ctx_blur.exception).lower())
        self.assertEqual(list((campaign.resolve_campaign_dir("venice_blur", self.cfg) / "ready").rglob("*.mp4")), [])

        # Blank solid frame fails loudly
        blank_vid = self.tmp / "src3" / "blank.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=5:d=7",
                "-f", "lavfi", "-i", "sine=f=440:d=7",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(blank_vid),
            ],
            check=True,
        )
        with self.assertRaises(music_video.MusicVideoVerificationError) as ctx_blank:
            music_video.verify_clip_frames_and_corners(
                blank_vid, min_seconds=5.0, max_seconds=9.0, require_no_audio=False, require_has_audio=True
            )
        self.assertIn("blank", str(ctx_blank.exception).lower())


if __name__ == "__main__":
    unittest.main()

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

from jarvis.clip_batch import deterministic_clip_name, run_clip_batch
from jarvis.clipper import main as clipper_main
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


if __name__ == "__main__":
    unittest.main()

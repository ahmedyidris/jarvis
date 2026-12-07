"""Silent vertical music-video campaign clipper driven by MP3 energy/chorus cut points."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

from . import campaign
from .captions import _decode_png_rgb, extract_verification_frame
from .clip_batch import deterministic_clip_name
from .clipper import check_ram_headroom, cut_vertical_highlight, probe_video
from .config import ensure_runtime_dirs, get_path, load_config, setup_logger
from .money import record_finished_clip
from .resilience import record_last_run
from .safety import assert_not_stopped, redact_text

DEFAULT_POST_SOUND_LINE = "Add the official sound Ghairak Mafeesh inside TikTok before posting"


class MusicVideoVerificationError(RuntimeError):
    """Raised loudly when a cut music-video clip fails frame, audio-strip, or corner/text checks."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


def _require_numpy() -> Any:
    """Return numpy or raise a clear error when optional video/audio dependencies are missing."""
    if np is None:
        raise RuntimeError("Optional dependency 'numpy' is required for music_video analysis.")
    return np


def select_mp3_chorus_sections(
    mp3_path: str | Path,
    *,
    count: int = 3,
    min_seconds: float = 22.0,
    max_seconds: float = 30.0,
    min_gap_seconds: float = 2.0,
) -> list[dict[str, float]]:
    """Use the MP3 audio track only to pick `count` strongest chorus/energy windows [start, end]."""
    _require_numpy()
    audio_file = Path(mp3_path).expanduser().resolve()
    if not audio_file.is_file():
        raise FileNotFoundError(f"MP3 file not found: {audio_file}")

    sr = 16000
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(audio_file), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed decoding MP3 {audio_file}: {proc.stderr.decode('utf-8', 'replace')}")

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    total_dur = len(samples) / sr
    if total_dur < float(min_seconds):
        raise ValueError(f"MP3 duration {total_dur:.2f}s is shorter than min_seconds={min_seconds}")

    hop = sr // 2  # 0.5s analysis frames
    n_frames = len(samples) // hop
    if n_frames <= 0:
        raise ValueError(f"MP3 {audio_file} produced zero analysis frames")

    rms = np.array(
        [float(np.sqrt(np.mean(samples[i * hop : (i + 1) * hop] ** 2))) for i in range(n_frames)],
        dtype=np.float32,
    )
    hann = np.hanning(1024).astype(np.float32)
    mags: list[np.ndarray] = []
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + 1024]
        if len(seg) < 1024:
            seg = np.pad(seg, (0, 1024 - len(seg)))
        mags.append(np.abs(np.fft.rfft(seg * hann)))
    mags_arr = np.asarray(mags, dtype=np.float32)
    flux = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        flux[1:] = np.maximum(0.0, mags_arr[1:] - mags_arr[:-1]).mean(axis=1)

    rms_scale = float(np.percentile(rms, 98)) or float(rms.max()) or 1.0
    flux_scale = float(np.percentile(flux, 98)) or float(flux.max()) or 1.0
    rms_n = rms / (rms_scale + 1e-9)
    flux_n = flux / (flux_scale + 1e-9)

    min_f = max(2, int(round(float(min_seconds) * 2.0)))
    max_f = max(min_f, int(round(float(max_seconds) * 2.0)))
    if min_f >= n_frames:
        return [{"start": 0.0, "end": round(min(float(max_seconds), total_dur), 2), "duration": round(min(float(max_seconds), total_dur), 2), "score": 1.0, "rms": 1.0, "drop_jump": 0.0}]

    cands: list[tuple[float, float, float, float, float]] = []
    for step_mode in (1, 0):  # Pass 1 prefers chorus starts with energetic head/tail; Pass 0 relaxes head/tail floor
        for s in range(0, n_frames - min_f + 1):
            pre8 = float(rms_n[max(0, s - 16) : s].mean()) if s > 0 else float(rms_n[0])
            pre3 = float(rms_n[max(0, s - 6) : s].mean()) if s > 0 else float(rms_n[0])
            post = float(rms_n[s : min(n_frames, s + 12)].mean())
            jump = max(0.0, post - pre8) + 0.5 * max(0.0, post - pre3)

            for length in range(min_f, min(max_f, n_frames - s) + 1, 2):
                e = s + length
                w_rms = rms_n[s:e]
                if step_mode:
                    head_mean = float(rms_n[s : min(e, s + 4)].mean())
                    tail_mean = float(rms_n[max(s, e - 4) : e].mean())
                    if head_mean < 0.5 or tail_mean < 0.5:
                        continue
                score = (
                    1.6 * float(w_rms.mean())
                    + 0.4 * float(flux_n[s:e].mean())
                    + 0.8 * jump
                    - 0.35 * float(w_rms.std())
                )
                cands.append((score, round(s * 0.5, 2), round(e * 0.5, 2), float(w_rms.mean()), float(jump)))
        if len(cands) >= count:
            break

    cands.sort(key=lambda item: item[0], reverse=True)
    picked: list[dict[str, float]] = []
    for score, s, e, mean_rms, jump in cands:
        if all(e <= prev["start"] - min_gap_seconds or s >= prev["end"] + min_gap_seconds for prev in picked):
            picked.append(
                {
                    "start": s,
                    "end": e,
                    "duration": round(e - s, 2),
                    "score": round(score, 4),
                    "rms": round(mean_rms, 4),
                    "drop_jump": round(jump, 4),
                }
            )
        if len(picked) >= int(count):
            break

    picked.sort(key=lambda item: item["start"])
    if len(picked) < int(count):
        raise ValueError(
            f"Could only select {len(picked)} non-overlapping {min_seconds}-{max_seconds}s sections from {audio_file.name}"
        )
    return picked


def _png_rows_to_array(png_path: Path) -> np.ndarray:
    _require_numpy()
    w, h, rows = _decode_png_rgb(png_path)
    arr = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(h, w, 3)
    return arr.astype(np.float32)


def verify_clip_frames_and_corners(
    clip_path: str | Path,
    *,
    expected_width: int = 1080,
    expected_height: int = 1920,
    min_seconds: float = 22.0,
    max_seconds: float = 30.0,
    require_no_audio: bool = True,
    require_has_audio: bool = False,
    sample_count: int = 5,
    min_median_sharpness: float = 8.0,
    corner_static_edge_max: float = 0.008,
    burned_bright_text_max: float = 0.0015,
) -> dict[str, Any]:
    """Run frame verification (dimensions, audio presence/absence, sharpness/blur, non-blank) and reject watermarks/logos."""
    _require_numpy()
    target = Path(clip_path).expanduser().resolve()
    if not target.is_file() or target.stat().st_size == 0:
        raise MusicVideoVerificationError(f"Frame check failed: missing or empty clip {target}")

    vinfo = probe_video(target)
    if (vinfo.width, vinfo.height) != (expected_width, expected_height):
        raise MusicVideoVerificationError(
            f"Frame check failed for {target.name}: dimensions {vinfo.width}x{vinfo.height} != {expected_width}x{expected_height}"
        )
    if vinfo.duration < float(min_seconds) - 0.25 or vinfo.duration > float(max_seconds) + 0.25:
        raise MusicVideoVerificationError(
            f"Frame check failed for {target.name}: duration {vinfo.duration:.2f}s outside [{min_seconds}, {max_seconds}]s"
        )
    if require_no_audio and vinfo.has_audio:
        raise MusicVideoVerificationError(
            f"Audio check failed for {target.name}: expected silent video with no sound track, found audio stream"
        )
    if require_has_audio and not vinfo.has_audio:
        raise MusicVideoVerificationError(
            f"Audio check failed for {target.name}: expected untouched original song audio, found no audio stream"
        )

    timestamps = np.linspace(0.5, max(0.6, vinfo.duration - 0.5), max(3, int(sample_count)))
    frames: list[np.ndarray] = []
    sharps: list[float] = []
    blur_step_y = max(1, expected_height // 640)
    blur_step_x = max(1, expected_width // 360)
    with tempfile.TemporaryDirectory(prefix="jarvis_mv_check_") as tmp_dir:
        tmp = Path(tmp_dir)
        for idx, ts in enumerate(timestamps):
            png = tmp / f"frame_{idx:02d}.png"
            extract_verification_frame(target, png, timestamp_s=float(ts))
            arr = _png_rows_to_array(png)
            if arr.shape[:2] != (expected_height, expected_width):
                raise MusicVideoVerificationError(
                    f"Frame check failed for {target.name}: extracted frame shape {arr.shape[:2]} != {(expected_height, expected_width)}"
                )
            luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            if float(luma.std()) < 4.0:
                raise MusicVideoVerificationError(
                    f"Frame check failed for {target.name} at {ts:.2f}s: blank or solid frame (luma_std={luma.std():.2f})"
                )
            blur_grid = luma[::blur_step_y, ::blur_step_x]
            lap = (
                blur_grid[1:-1, 1:-1] * 4.0
                - blur_grid[:-2, 1:-1]
                - blur_grid[2:, 1:-1]
                - blur_grid[1:-1, :-2]
                - blur_grid[1:-1, 2:]
            )
            sharps.append(float(lap.var()))
            frames.append(luma)

    median_sharpness = float(np.median(sharps)) if sharps else 0.0
    if min_median_sharpness > 0.0 and median_sharpness < float(min_median_sharpness):
        raise MusicVideoVerificationError(
            f"Blur check failed for {target.name}: median Laplacian sharpness {median_sharpness:.2f} < {min_median_sharpness:.2f}",
            {"median_sharpness": round(median_sharpness, 2), "frame_sharpness": [round(s, 2) for s in sharps]},
        )

    stack = np.stack(frames, axis=0)  # (N, H, W)
    # Downsample 3x cleanly for fast gradient analysis while retaining corner/text strokes (~360x640)
    step_y = max(1, expected_height // 360)
    step_x = max(1, expected_width // 202)
    small = stack[:, ::step_y, ::step_x]
    dx = np.abs(np.diff(small, axis=2, prepend=small[:, :, :1]))
    dy = np.abs(np.diff(small, axis=1, prepend=small[:, :1, :]))
    grad = dx + dy

    # 1) Corner channel logo / watermark check: static high-contrast edges persisting across frames in any corner.
    sh, sw = small.shape[1:]
    ch, cw = max(8, int(sh * 0.18)), max(8, int(sw * 0.30))
    med_grad = np.median(grad, axis=0)
    t_std = np.std(small, axis=0)
    static_edge_map = (med_grad > 35.0) & (t_std < 20.0)
    corner_boxes = {
        "top_left": static_edge_map[:ch, :cw],
        "top_right": static_edge_map[:ch, sw - cw :],
        "bottom_left": static_edge_map[sh - ch :, :cw],
        "bottom_right": static_edge_map[sh - ch :, sw - cw :],
    }
    corner_scores = {k: round(float(box.mean()), 5) for k, box in corner_boxes.items()}
    worst_corner, worst_corner_val = max(corner_scores.items(), key=lambda kv: kv[1])
    if worst_corner_val > corner_static_edge_max:
        raise MusicVideoVerificationError(
            f"Watermark/logo check failed for {target.name}: static corner overlay detected in {worst_corner} "
            f"(score={worst_corner_val:.5f} > {corner_static_edge_max})",
            {"corner_scores": corner_scores},
        )

    # 2) Burned text / corner text / end-credit overlay check: sharp bright pixels persistent across nearby frames.
    corner_mask = np.zeros((sh, sw), dtype=bool)
    corner_mask[:ch, :cw] = True
    corner_mask[:ch, sw - cw :] = True
    corner_mask[sh - ch :, :cw] = True
    corner_mask[sh - ch :, sw - cw :] = True

    max_bright_frame = 0.0
    max_bright_corner = 0.0
    for i in range(len(small) - 1):
        near_same = np.abs(small[i + 1] - small[i]) < 12.0
        bright_stroke = (small[i] > 200.0) & (grad[i] > 80.0) & near_same
        max_bright_frame = max(max_bright_frame, float(bright_stroke.mean()))
        max_bright_corner = max(max_bright_corner, float(bright_stroke[corner_mask].mean()))

    if max_bright_corner > burned_bright_text_max or max_bright_frame > burned_bright_text_max:
        raise MusicVideoVerificationError(
            f"Burned text/watermark check failed for {target.name}: static bright overlay detected "
            f"(frame={max_bright_frame:.5f}, corner={max_bright_corner:.5f} > {burned_bright_text_max})",
            {
                "corner_scores": corner_scores,
                "max_bright_frame": round(max_bright_frame, 5),
                "max_bright_corner": round(max_bright_corner, 5),
            },
        )

    # 3) Check for black pillarbox/letterbox border bands along outer 6% horizontal edges
    left_band = float(small[:, :, : max(4, sw // 16)].mean())
    right_band = float(small[:, :, sw - max(4, sw // 16) :].mean())
    left_std = float(small[:, :, : max(4, sw // 16)].std())
    right_std = float(small[:, :, sw - max(4, sw // 16) :].std())
    if (left_band < 8.0 and left_std < 3.0) or (right_band < 8.0 and right_std < 3.0):
        raise MusicVideoVerificationError(
            f"Crop check failed for {target.name}: black border/pillarbox detected (left_luma={left_band:.1f}, right_luma={right_band:.1f})"
        )

    return {
        "passed": True,
        "width": vinfo.width,
        "height": vinfo.height,
        "duration_s": round(vinfo.duration, 3),
        "has_audio": vinfo.has_audio,
        "frames_checked": len(frames),
        "median_sharpness": round(median_sharpness, 2),
        "corner_scores": corner_scores,
        "max_bright_frame": round(max_bright_frame, 5),
        "max_bright_corner": round(max_bright_corner, 5),
    }


def write_music_post_txt(dest_path: Path, clip_filename: str, sound_line: str = DEFAULT_POST_SOUND_LINE) -> Path:
    content = f"{clip_filename}\n{sound_line}\n"
    campaign._atomic_write_text(dest_path, content)
    return dest_path


def run_music_video_campaign(
    video_path: str | Path,
    mp3_path: str | Path,
    *,
    name: str = "kairokid",
    count: int = 3,
    min_seconds: float = 22.0,
    max_seconds: float = 30.0,
    cfg: dict[str, Any] | None = None,
    sound_line: str = DEFAULT_POST_SOUND_LINE,
    section_selector: Any | None = None,
    frame_verifier: Any | None = None,
) -> dict[str, Any]:
    """Cut `count` silent 1080x1920 centered vertical clips driven by MP3 peaks and verify frames/corners."""
    config = copy.deepcopy(cfg or load_config())
    ensure_runtime_dirs(config, include_clips=True)
    safe_name = campaign.sanitize_campaign_name(name)
    assert_not_stopped(config, f"music_video:{safe_name}")
    check_ram_headroom(config)

    vid_file = Path(video_path).expanduser().resolve()
    aud_file = Path(mp3_path).expanduser().resolve()
    if not vid_file.is_file():
        raise FileNotFoundError(f"Music video not found: {vid_file}")
    if not aud_file.is_file():
        raise FileNotFoundError(f"Audio track not found: {aud_file}")

    vinfo = probe_video(vid_file)
    log = setup_logger(f"jarvis.music_video.{safe_name}", get_path(config, "logs_dir") / "campaign.log")

    clips_cfg = config.setdefault("clips", {})
    clips_cfg["output_width"] = 1080
    clips_cfg["output_height"] = 1920
    clips_cfg["crop_mode"] = "center"
    clips_cfg["strip_audio"] = True
    clips_cfg["preset"] = str(clips_cfg.get("music_preset", "medium"))
    clips_cfg["crf"] = str(clips_cfg.get("music_crf", "16"))

    selector = section_selector or select_mp3_chorus_sections
    sections = selector(aud_file, count=count, min_seconds=min_seconds, max_seconds=max_seconds)
    verifier = frame_verifier or verify_clip_frames_and_corners

    campaign_dir = campaign.resolve_campaign_dir(safe_name, config)
    ready_dir = campaign_dir / "ready"
    rejected_dir = campaign_dir / "rejected"
    clips_list_path = campaign_dir / "clips.json"
    work_dir = campaign.resolve_campaign_work_dir(safe_name, config) / "render"
    work_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    clip_records: list[dict[str, Any]] = []
    failures: list[str] = []

    for idx, sec in enumerate(sections, start=1):
        start_s = float(sec["start"])
        end_s = min(float(sec["end"]), float(vinfo.duration))
        out_name = deterministic_clip_name(
            vid_file.stem,
            idx,
            start_s,
            end_s,
            source_path=vid_file,
        )
        staged_mp4 = work_dir / out_name
        cut_vertical_highlight(
            vid_file,
            staged_mp4,
            start_s,
            end_s,
            vinfo.has_audio,
            config,
            log,
        )
        check_res: dict[str, Any]
        passed = True
        violation: str | None = None
        try:
            check_res = verifier(
                staged_mp4,
                expected_width=1080,
                expected_height=1920,
                min_seconds=min_seconds,
                max_seconds=max_seconds,
                require_no_audio=True,
            )
        except MusicVideoVerificationError as exc:
            passed = False
            violation = redact_text(str(exc), preserve_home=True)
            check_res = {"passed": False, "error": violation, **exc.details}
            failures.append(f"{out_name}: {violation}")

        stem = staged_mp4.stem
        target_root = ready_dir if passed else rejected_dir
        dest_bucket = target_root / stem
        if passed and (rejected_dir / stem).exists():
            shutil.rmtree(rejected_dir / stem, ignore_errors=True)
        if not passed and (ready_dir / stem).exists():
            shutil.rmtree(ready_dir / stem, ignore_errors=True)
        dest_bucket.mkdir(parents=True, exist_ok=True)
        final_mp4 = dest_bucket / out_name
        shutil.move(str(staged_mp4), str(final_mp4))
        post_txt_path = write_music_post_txt(dest_bucket / "post.txt", out_name, sound_line=sound_line)

        rec_row = {}
        if passed:
            rec_row = record_finished_clip(
                final_mp4,
                campaign_id=None,
                cfg=config,
                db_path=get_path(config, "data_dir") / "money.db",
            )

        clip_records.append(
            {
                "filename": out_name,
                "clip_path": redact_text(str(final_mp4), preserve_home=True),
                "post_txt": redact_text(str(post_txt_path), preserve_home=True),
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "duration_s": round(end_s - start_s, 2),
                "passed_rules": passed,
                "violations": [violation] if violation else [],
                "frame_check": check_res,
                "mp3_score": sec.get("score"),
                "ledger_id": rec_row.get("id") if isinstance(rec_row, dict) else None,
            }
        )

    campaign._write_clips_list_file(
        clips_list_path,
        campaign=safe_name,
        source=str(vid_file),
        target_count=count,
        status="failed" if failures else "completed",
        audience_note=sound_line,
        clip_records=clip_records,
    )

    if failures:
        raise MusicVideoVerificationError(
            f"Campaign '{safe_name}' failed frame/watermark checks (kept failing clips out of {ready_dir}): "
            + "; ".join(failures),
            {"failures": failures, "clips_list": str(clips_list_path)},
        )

    record_last_run(config, source=f"music_video:{safe_name}")
    return {
        "campaign": safe_name,
        "campaign_dir": str(campaign_dir),
        "ready_dir": str(ready_dir),
        "clips_list": str(clips_list_path),
        "clips_cut": len(clip_records),
        "ready_count": sum(1 for r in clip_records if r["passed_rules"]),
        "rejected_count": sum(1 for r in clip_records if not r["passed_rules"]),
        "clips": clip_records,
    }


def run_audio_preserved_shorts_batch(
    clip_specs: list[dict[str, Any]],
    *,
    name: str,
    min_seconds: float = 25.0,
    max_seconds: float = 45.0,
    cfg: dict[str, Any] | None = None,
    frame_verifier: Any | None = None,
) -> dict[str, Any]:
    """Cut 1080x1920 centered vertical Shorts preserving untouched original song audio and distinct post.txt files."""
    if not clip_specs:
        raise ValueError("clip_specs must not be empty")
    config = copy.deepcopy(cfg or load_config())
    ensure_runtime_dirs(config, include_clips=True)
    safe_name = campaign.sanitize_campaign_name(name)
    assert_not_stopped(config, f"shorts_batch:{safe_name}")
    check_ram_headroom(config)

    log = setup_logger(f"jarvis.shorts.{safe_name}", get_path(config, "logs_dir") / "campaign.log")

    clips_cfg = config.setdefault("clips", {})
    clips_cfg["output_width"] = 1080
    clips_cfg["output_height"] = 1920
    clips_cfg["crop_mode"] = "center"
    clips_cfg["strip_audio"] = False
    clips_cfg["copy_audio"] = True
    clips_cfg["preset"] = str(clips_cfg.get("music_preset", "medium"))
    clips_cfg["crf"] = str(clips_cfg.get("music_crf", "16"))

    verifier = frame_verifier or verify_clip_frames_and_corners
    campaign_dir = campaign.resolve_campaign_dir(safe_name, config)
    ready_dir = campaign_dir / "ready"
    rejected_dir = campaign_dir / "rejected"
    clips_list_path = campaign_dir / "clips.json"
    work_dir = campaign.resolve_campaign_work_dir(safe_name, config) / "render"
    work_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    clip_records: list[dict[str, Any]] = []
    failures: list[str] = []

    for idx, spec in enumerate(clip_specs, start=1):
        vid_file = Path(spec["video"]).expanduser().resolve()
        if not vid_file.is_file():
            raise FileNotFoundError(f"Source video not found: {vid_file}")
        vinfo = probe_video(vid_file)
        if not vinfo.has_audio:
            raise MusicVideoVerificationError(f"Source video {vid_file.name} has no audio stream to keep untouched")

        start_s = float(spec["start"])
        end_s = min(float(spec["end"]), float(vinfo.duration))
        caption = str(spec["caption"]).strip()
        if not caption:
            raise ValueError(f"Clip {idx} caption must not be empty")

        out_name = deterministic_clip_name(
            vid_file.stem,
            idx,
            start_s,
            end_s,
            source_path=vid_file,
        )
        staged_mp4 = work_dir / out_name
        cut_vertical_highlight(
            vid_file,
            staged_mp4,
            start_s,
            end_s,
            vinfo.has_audio,
            config,
            log,
        )
        passed = True
        violation: str | None = None
        try:
            check_res = verifier(
                staged_mp4,
                expected_width=1080,
                expected_height=1920,
                min_seconds=min_seconds,
                max_seconds=max_seconds,
                require_no_audio=False,
                require_has_audio=True,
                min_median_sharpness=float(spec.get("min_median_sharpness", 8.0)),
            )
        except MusicVideoVerificationError as exc:
            passed = False
            violation = redact_text(str(exc), preserve_home=True)
            check_res = {"passed": False, "error": violation, **exc.details}
            failures.append(f"{out_name}: {violation}")

        stem = staged_mp4.stem
        target_root = ready_dir if passed else rejected_dir
        dest_bucket = target_root / stem
        if passed and (rejected_dir / stem).exists():
            shutil.rmtree(rejected_dir / stem, ignore_errors=True)
        if not passed and (ready_dir / stem).exists():
            shutil.rmtree(ready_dir / stem, ignore_errors=True)
        dest_bucket.mkdir(parents=True, exist_ok=True)
        final_mp4 = dest_bucket / out_name
        shutil.move(str(staged_mp4), str(final_mp4))
        post_txt_path = dest_bucket / "post.txt"
        campaign._atomic_write_text(post_txt_path, caption + "\n")

        clip_records.append(
            {
                "filename": out_name,
                "source": redact_text(str(vid_file), preserve_home=True),
                "clip_path": redact_text(str(final_mp4), preserve_home=True),
                "post_txt": redact_text(str(post_txt_path), preserve_home=True),
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "duration_s": round(end_s - start_s, 2),
                "passed_rules": passed,
                "violations": [violation] if violation else [],
                "frame_check": check_res,
            }
        )

    campaign._write_clips_list_file(
        clips_list_path,
        campaign=safe_name,
        source=str(clip_specs[0]["video"]),
        target_count=len(clip_specs),
        status="failed" if failures else "completed",
        audience_note="Original song audio untouched; not registered or posted.",
        clip_records=clip_records,
    )

    if failures:
        raise MusicVideoVerificationError(
            f"Campaign '{safe_name}' failed frame/blur/watermark checks (kept failing clips out of {ready_dir}): "
            + "; ".join(failures),
            {"failures": failures, "clips_list": str(clips_list_path)},
        )

    record_last_run(config, source=f"shorts_batch:{safe_name}")
    return {
        "campaign": safe_name,
        "campaign_dir": str(campaign_dir),
        "ready_dir": str(ready_dir),
        "clips_list": str(clips_list_path),
        "clips_cut": len(clip_records),
        "ready_count": sum(1 for r in clip_records if r["passed_rules"]),
        "rejected_count": sum(1 for r in clip_records if not r["passed_rules"]),
        "clips": clip_records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.music_video",
        description="Cut silent 1080x1920 centered vertical music-video clips using MP3 chorus peaks.",
    )
    parser.add_argument("video", help="Source music video (.mp4/.mov/.webm)")
    parser.add_argument("mp3", help="Source MP3 audio track used only to choose cut points")
    parser.add_argument("--name", default="kairokid", help="Campaign name")
    parser.add_argument("--count", type=int, default=3, help="Number of clips to cut")
    parser.add_argument("--min-seconds", type=float, default=22.0, help="Minimum clip duration")
    parser.add_argument("--max-seconds", type=float, default=30.0, help="Maximum clip duration")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    try:
        res = run_music_video_campaign(
            args.video,
            args.mp3,
            name=args.name,
            count=args.count,
            min_seconds=args.min_seconds,
            max_seconds=args.max_seconds,
            cfg=cfg,
        )
    except MusicVideoVerificationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Campaign '{res['campaign']}': {res['ready_count']} ready clips in {res['ready_dir']} "
        f"(list: {res['clips_list']})"
    )
    for item in res["clips"]:
        print(f"  {item['filename']} [{item['start_s']:.2f}s..{item['end_s']:.2f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

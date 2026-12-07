"""Clip brain pipeline for Jarvis: local transcription + highlight selection + vertical cut."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from jarvis.approvals import mark_approved_executed, require_or_queue
from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, get_user_home, load_config, setup_logger
from jarvis.safety import LowMemoryError, assert_not_stopped, read_meminfo

CAPTION_MIN_LANGUAGE_PROB = 0.75
MIN_CLIP_LANGUAGE_PROBABILITY = CAPTION_MIN_LANGUAGE_PROB
SEGMENT_MIN_S = 20.0
SEGMENT_MAX_S = 45.0
SEGMENT_HARD_DISCARD_S = 15.0

_SENTENCE_END_CHARS = (".", "!", "?")
_CLAUSE_END_CHARS = (",", ";", ":")
_TRAILING_CLOSERS = "\"')]}”’"


@dataclass
class VideoInfo:
    """Basic media metadata returned by ffprobe."""

    duration: float
    has_video: bool
    has_audio: bool
    width: int
    height: int


def probe_video(video_path: Path) -> VideoInfo:
    """Inspect duration and streams using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise ValueError(f"ffprobe failed for {video_path.name}: {proc.stderr.strip()}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid ffprobe JSON for {video_path.name}") from exc

    streams = data.get("streams") or []
    has_video = False
    has_audio = False
    width = 0
    height = 0
    for stream in streams:
        ctype = stream.get("codec_type")
        if ctype == "video" and not has_video:
            has_video = True
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
        elif ctype == "audio":
            has_audio = True

    try:
        duration = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    if not has_video or not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"Video {video_path.name} has no playable video stream or invalid duration ({duration})")

    return VideoInfo(
        duration=duration,
        has_video=has_video,
        has_audio=has_audio,
        width=width,
        height=height,
    )


def transcribe_video(
    video_path: Path,
    cfg: dict[str, Any],
    logger: logging.Logger,
    *,
    has_audio: bool = True,
    meta_out: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Transcribe audio locally using faster-whisper, falling back cleanly if unavailable."""
    if not has_audio:
        reason = f"Video {video_path.name} has no audio stream"
        logger.info("Skipping transcription for %s (no audio stream)", video_path.name)
        if meta_out is not None:
            meta_out.update({"gate": "failed", "failed": True, "skipped": False, "error": reason})
        return [], None

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        reason = "faster-whisper is not installed in this Python interpreter"
        logger.error("Transcription failed for %s: %s", video_path.name, reason)
        if meta_out is not None:
            meta_out.update({"gate": "failed", "failed": True, "skipped": False, "error": reason})
        return [], None

    clips_cfg = cfg.get("clips", {})
    primary_size = str(clips_cfg.get("whisper_model", "base"))
    fallback_size = str(clips_cfg.get("whisper_fallback_model", "tiny"))
    compute_type = str(clips_cfg.get("whisper_compute_type", "int8"))
    device = str(clips_cfg.get("whisper_device", "cpu"))

    models_to_try = [primary_size]
    if fallback_size and fallback_size != primary_size:
        models_to_try.append(fallback_size)

    model = None
    used_model: str | None = None
    last_load_err = ""
    for idx, size in enumerate(models_to_try):
        try:
            logger.info("Loading faster-whisper model '%s' (%s, %s)", size, device, compute_type)
            try:
                model = WhisperModel(size, device=device, compute_type=compute_type, local_files_only=True)
            except Exception:
                model = WhisperModel(size, device=device, compute_type=compute_type)
            used_model = size
            if idx > 0:
                logger.error(
                    "WHISPER FALLBACK ENGAGED: primary model '%s' failed (%s); falling back to '%s' for %s",
                    primary_size,
                    last_load_err,
                    used_model,
                    video_path.name,
                )
            break
        except Exception as exc:
            last_load_err = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed loading whisper model '%s': %s", size, exc)

    if model is None:
        reason = f"No faster-whisper model could be loaded ({last_load_err or 'unknown error'})"
        logger.error("Transcription failed for %s: %s", video_path.name, reason)
        if meta_out is not None:
            meta_out.update({"gate": "failed", "failed": True, "skipped": False, "error": reason})
        return [], None

    try:
        language = clips_cfg.get("whisper_language")
        segments_iter, info = model.transcribe(
            str(video_path),
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            language=language,
            condition_on_previous_text=False,
            word_timestamps=True,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        det_lang = getattr(info, "language", None)
        raw_prob = getattr(info, "language_probability", None)
        prob_val = (
            float(raw_prob)
            if isinstance(raw_prob, (int, float))
            and not isinstance(raw_prob, bool)
            and math.isfinite(float(raw_prob))
            else None
        )
        prob_display = f"{prob_val:.2f}" if prob_val is not None else "None"
        min_prob = float(
            clips_cfg.get(
                "CAPTION_MIN_LANGUAGE_PROB",
                clips_cfg.get("caption_min_language_prob", CAPTION_MIN_LANGUAGE_PROB),
            )
        )
        expected_lang = str(clips_cfg.get("expected_language") or clips_cfg.get("whisper_language") or "en").strip().lower()
        det_lang_norm = str(det_lang or "").strip().lower()
        logger.info(
            "Clip transcribe model=%s info.language=%s expected=%s info.language_probability=%s threshold=%.2f",
            used_model,
            det_lang,
            expected_lang,
            prob_display,
            min_prob,
        )
        if prob_val is None:
            reason = f"Unknown or missing language probability (None) for detected language '{det_lang}'"
            logger.warning("Skipping captions for %s: %s", video_path.name, reason)
            if meta_out is not None:
                meta_out.update(
                    {
                        "gate": "skipped",
                        "skipped": True,
                        "skip_reason": reason,
                        "detected_language": det_lang,
                        "language_probability": None,
                    }
                )
            return [], used_model

        if prob_val < min_prob:
            reason = (
                f"Low language probability ({prob_display} < {min_prob:.2f}) "
                f"for detected language '{det_lang}'"
            )
            logger.warning(
                "Skipping captions for %s: low_confidence language=%s probability=%s (below %.2f threshold)",
                video_path.name,
                det_lang,
                prob_display,
                min_prob,
            )
            if meta_out is not None:
                meta_out.update(
                    {
                        "gate": "low_confidence",
                        "skipped": True,
                        "skip_reason": reason,
                        "detected_language": det_lang,
                        "language_probability": round(prob_val, 4),
                    }
                )
            return [], used_model

        if det_lang_norm != expected_lang:
            reason = (
                f"Detected language '{det_lang}' does not match expected language '{expected_lang}'"
            )
            logger.warning("Skipping captions for %s: %s", video_path.name, reason)
            if meta_out is not None:
                meta_out.update(
                    {
                        "gate": "language_mismatch",
                        "skipped": True,
                        "skip_reason": reason,
                        "detected_language": det_lang,
                        "language_probability": round(prob_val, 4),
                    }
                )
            return [], used_model

        segments: list[dict[str, Any]] = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if text:
                entry: dict[str, Any] = {
                    "start": round(float(seg.start), 2),
                    "end": round(float(seg.end), 2),
                    "text": text,
                }
                raw_words = getattr(seg, "words", None)
                if isinstance(raw_words, (list, tuple)):
                    clean_words: list[dict[str, Any]] = []
                    for w in raw_words:
                        w_txt = str(getattr(w, "word", "") or "")
                        w_start = getattr(w, "start", None)
                        w_end = getattr(w, "end", None)
                        if (
                            w_txt.strip()
                            and isinstance(w_start, (int, float))
                            and not isinstance(w_start, bool)
                            and isinstance(w_end, (int, float))
                            and not isinstance(w_end, bool)
                        ):
                            clean_words.append(
                                {
                                    "word": w_txt,
                                    "start": round(float(w_start), 3),
                                    "end": round(float(w_end), 3),
                                }
                            )
                    if clean_words:
                        entry["words"] = clean_words
                segments.append(entry)
        word_count = sum(len(seg.get("words") or []) for seg in segments)
        if not segments:
            reason = "Transcription produced zero speech segments"
            if meta_out is not None:
                meta_out.update(
                    {
                        "gate": "failed",
                        "failed": True,
                        "skipped": False,
                        "error": reason,
                        "detected_language": det_lang,
                        "language_probability": round(prob_val, 4),
                        "word_count": 0,
                    }
                )
        elif meta_out is not None:
            meta_out.update(
                {
                    "gate": "passed",
                    "failed": False,
                    "skipped": False,
                    "detected_language": det_lang,
                    "language_probability": round(prob_val, 4),
                    "word_count": word_count,
                }
            )
        logger.info("Transcribed %s: %d speech segments, %d words (model=%s)", video_path.name, len(segments), word_count, used_model)
        return segments, used_model
    except Exception as exc:
        reason = f"Transcription failed for {video_path.name}: {exc}"
        logger.warning(reason)
        if meta_out is not None:
            meta_out.update({"gate": "failed", "failed": True, "skipped": False, "error": reason})
        return [], used_model


def format_transcript(segments: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Format timestamped transcript lines while capping size."""
    lines: list[str] = []
    total_len = 0
    for seg in segments:
        line = f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text']}"
        if total_len + len(line) + 1 > max_chars:
            lines.append("... (transcript truncated)")
            break
        lines.append(line)
        total_len += len(line) + 1
    return "\n".join(lines)


def clamp_highlight_window(
    raw_start: Any,
    raw_end: Any,
    duration: float,
    *,
    min_len: float = 15.0,
    max_len: float = 30.0,
    default_len: float = 25.0,
) -> tuple[float, float, str]:
    """Validate and clamp a highlight window [start, end] inside [0, duration]."""
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"Invalid video duration: {duration}")

    fallback_end = round(min(default_len, duration), 2)

    try:
        start = float(raw_start)
        end = float(raw_end)
    except (TypeError, ValueError):
        return 0.0, fallback_end, "fallback_invalid_numbers"

    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        return 0.0, fallback_end, "fallback_invalid_range"

    eff_min = min(min_len, duration)
    eff_max = min(max_len, duration)

    start = max(0.0, min(start, max(0.0, duration - eff_min)))
    end = max(start + eff_min, min(end, duration))

    if end - start > eff_max:
        end = start + eff_max

    if end - start < eff_min:
        end = min(duration, start + eff_min)
        if end - start < eff_min:
            start = max(0.0, end - eff_min)

    return round(start, 2), round(end, 2), "brain_selected"


def choose_highlight_window(
    segments: list[dict[str, Any]],
    duration: float,
    cfg: dict[str, Any],
    logger: logging.Logger,
    brain: GroqBrain | None = None,
) -> dict[str, Any]:
    """Ask the cloud brain for the best 15-30s clip window from transcript text only."""
    clips_cfg = cfg.get("clips", {})
    min_len = float(clips_cfg.get("min_clip_seconds", 15))
    max_len = float(clips_cfg.get("max_clip_seconds", 30))
    default_len = float(clips_cfg.get("default_clip_seconds", 25))
    fallback_end = round(min(default_len, duration), 2)

    if not segments:
        return {
            "start": 0.0,
            "end": fallback_end,
            "source": "fallback_empty_transcript",
            "reason": "No speech transcript available; using default opening window.",
            "model": None,
        }

    transcript_text = format_transcript(segments)
    system_prompt = (
        "You are a video highlight editor. Given ONLY a timestamped transcript and total "
        "video duration in seconds, pick the single most engaging continuous window between "
        f"{int(min_len)} and {int(max_len)} seconds long. "
        'Reply strictly with a JSON object: {"start": number, "end": number, "reason": "short summary"}.'
    )
    user_prompt = (
        f"Total video duration: {duration:.2f} seconds.\n"
        f"Target clip length: {int(min_len)} to {int(max_len)} seconds.\n\n"
        f"Transcript:\n{transcript_text}"
    )

    client = brain or GroqBrain(cfg, logger=logger)
    result = client.ask_json(system_prompt, user_prompt)
    if not result.ok or not isinstance(result.parsed_json, dict):
        return {
            "start": 0.0,
            "end": fallback_end,
            "source": "fallback_offline" if result.offline else "fallback_invalid_json",
            "reason": result.error or "Brain did not return valid JSON; using default opening window.",
            "model": result.model,
        }

    payload = result.parsed_json
    start, end, status = clamp_highlight_window(
        payload.get("start"),
        payload.get("end"),
        duration,
        min_len=min_len,
        max_len=max_len,
        default_len=default_len,
    )
    reason = str(payload.get("reason") or "Selected by cloud brain.")[:240]
    if status != "brain_selected":
        reason = f"{status}; reverted to default opening window."

    return {
        "start": start,
        "end": end,
        "source": status,
        "reason": reason,
        "model": result.model,
    }


def _extract_timed_words(segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """Flatten word-level timestamps from transcript segments in strictly sorted order."""
    words: list[dict[str, Any]] = []
    for seg in segments:
        raw_words = seg.get("words") or []
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            token = str(item.get("word") or item.get("text") or "").strip()
            if not token:
                continue
            try:
                w_start = float(item["start"])
                w_end = float(item["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(w_start) and math.isfinite(w_end)):
                continue
            w_start = max(0.0, min(w_start, duration))
            w_end = max(w_start, min(w_end, duration))
            words.append({"word": token, "start": round(w_start, 3), "end": round(w_end, 3)})
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def _word_boundary_kind(words: list[dict[str, Any]], idx: int) -> str:
    """Classify the boundary right after words[idx]: 'sentence', 'pause', or 'word'."""
    token = words[idx]["word"].strip().rstrip(_TRAILING_CLOSERS)
    if token.endswith(_SENTENCE_END_CHARS):
        return "sentence"
    next_gap = (words[idx + 1]["start"] - words[idx]["end"]) if idx + 1 < len(words) else 0.0
    if token.endswith(_CLAUSE_END_CHARS) or next_gap >= 0.30:
        return "pause"
    return "word"


def select_sentence_segments(
    segments: list[dict[str, Any]],
    duration: float,
    cfg: dict[str, Any],
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Partition word-timestamped speech into 20-45s sentence-aligned windows, discarding <15s."""
    if not math.isfinite(duration) or duration <= 0.0:
        return []

    clips_cfg = cfg.get("clips", {})
    min_s = float(clips_cfg.get("SEGMENT_MIN_S", SEGMENT_MIN_S))
    max_s = float(clips_cfg.get("SEGMENT_MAX_S", SEGMENT_MAX_S))
    hard_discard_s = float(clips_cfg.get("SEGMENT_HARD_DISCARD_S", SEGMENT_HARD_DISCARD_S))

    words = _extract_timed_words(segments, duration)
    n = len(words)
    if n == 0:
        logger.info("No word-level timestamps found for sentence segmentation; returning no windows.")
        return []

    boundary_kinds = [_word_boundary_kind(words, k) for k in range(n)]
    is_sent_end = [kind == "sentence" for kind in boundary_kinds]
    is_sent_start = [k == 0 or is_sent_end[k - 1] for k in range(n)]

    next_sent_end = [n] * n
    nxt = n
    for k in range(n - 1, -1, -1):
        if is_sent_end[k]:
            nxt = k + 1
        next_sent_end[k] = nxt

    neg_inf = float("-inf")
    dp = [neg_inf] * (n + 1)
    back: list[tuple[int, bool] | None] = [None] * (n + 1)
    dp[0] = 0.0

    for i in range(n):
        if dp[i] == neg_inf:
            continue
        if is_sent_start[i]:
            skip_to = next_sent_end[i]
            if skip_to > i and dp[i] > dp[skip_to]:
                dp[skip_to] = dp[i]
                back[skip_to] = (i, False)

        start_t = words[i]["start"]
        for j in range(i + 1, n + 1):
            end_t = min(duration, words[j - 1]["end"])
            span = end_t - start_t
            if span > max_s:
                break
            if span < hard_discard_s:
                continue

            sub20_penalty = 40.0 if span < min_s else 0.0
            if j == n or is_sent_end[j - 1]:
                b_penalty = 0.0
            elif boundary_kinds[j - 1] == "pause":
                b_penalty = 195.0
            else:
                b_penalty = 200.0

            balance_penalty = 0.05 * abs(span - 30.0)
            seg_score = (span * 10.0) - 5.0 - sub20_penalty - b_penalty - balance_penalty
            cand = dp[i] + seg_score
            if cand > dp[j]:
                dp[j] = cand
                back[j] = (i, True)

    best_end = max(range(n + 1), key=lambda k: dp[k])
    if dp[best_end] <= 0.0:
        logger.info("All candidate speech segments were below %.1fs; discarding clip.", hard_discard_s)
        return []

    chosen_ranges: list[tuple[int, int]] = []
    cur = best_end
    while cur > 0 and back[cur] is not None:
        prev, is_keep = back[cur]
        if is_keep:
            chosen_ranges.append((prev, cur))
        cur = prev
    chosen_ranges.reverse()

    windows: list[dict[str, Any]] = []
    for i, j in chosen_ranges:
        chunk_words = [dict(w) for w in words[i:j]]
        start_s = round(chunk_words[0]["start"], 3)
        end_s = round(min(duration, chunk_words[-1]["end"]), 3)
        windows.append(
            {
                "start": start_s,
                "end": end_s,
                "words": chunk_words,
                "text": " ".join(w["word"] for w in chunk_words).strip(),
                "selection_source": "sentence_boundary_dp",
                "selection_reason": (
                    f"Sentence-boundary segment ({round(end_s - start_s, 2)}s within {min_s:.0f}-{max_s:.0f}s target)."
                ),
                "brain_model": None,
            }
        )
    return windows


def build_ffmpeg_command(
    input_path: Path,
    temp_output_path: Path,
    start: float,
    end: float,
    has_audio: bool,
    cfg: dict[str, Any],
    *,
    crop_mode: str | None = None,
    strip_audio: bool | None = None,
    copy_audio: bool | None = None,
) -> list[str]:
    """Construct the reference vertical MP4 ffmpeg command (pad or centered crop)."""
    clips_cfg = cfg.get("clips", {})
    width = int(clips_cfg.get("output_width", 720))
    height = int(clips_cfg.get("output_height", 1280))
    vcodec = str(clips_cfg.get("video_codec", "libx264"))
    preset = str(clips_cfg.get("preset", "veryfast"))
    crf = str(clips_cfg.get("crf", 23))
    pix_fmt = str(clips_cfg.get("pix_fmt", "yuv420p"))
    acodec = str(clips_cfg.get("audio_codec", "aac"))
    mode = str(crop_mode or clips_cfg.get("crop_mode", "pad")).strip().lower()
    mute_audio = bool(clips_cfg.get("strip_audio", False) if strip_audio is None else strip_audio)
    copy_original_audio = bool(clips_cfg.get("copy_audio", False) if copy_audio is None else copy_audio)

    clip_len = max(0.5, round(end - start, 3))
    if mode == "center":
        vf = (
            f"crop=w='trunc(min(iw,ih*{width}/{height})/2)*2':"
            f"h='trunc(min(ih,iw*{height}/{width})/2)*2':"
            f"x='(iw-ow)/2':y='(ih-oh)/2',"
            f"scale={width}:{height}:flags=lanczos,setsar=1"
        )
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{clip_len:.3f}",
        "-vf",
        vf,
        "-c:v",
        vcodec,
        "-preset",
        preset,
        "-crf",
        crf,
        "-pix_fmt",
        pix_fmt,
    ]
    if has_audio and not mute_audio:
        cmd.extend(["-c:a", "copy" if copy_original_audio else acodec])
    else:
        cmd.append("-an")

    cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(temp_output_path)])
    return cmd


def cut_vertical_highlight(
    input_path: Path,
    output_path: Path,
    start: float,
    end: float,
    has_audio: bool,
    cfg: dict[str, Any],
    logger: logging.Logger,
) -> Path:
    """Render the vertical highlight clip using atomic write + retry/backoff."""
    clips_cfg = cfg.get("clips", {})
    retries = max(1, int(clips_cfg.get("ffmpeg_retries", 3)))
    backoff = float(clips_cfg.get("ffmpeg_retry_backoff_seconds", 1.5))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.stem}.tmp.{os.getpid()}.mp4")

    last_err = ""
    for attempt in range(retries):
        cmd = build_ffmpeg_command(input_path, temp_path, start, end, has_audio, cfg)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
            if proc.returncode == 0 and temp_path.is_file() and temp_path.stat().st_size > 0:
                os.replace(temp_path, output_path)
                logger.info("Rendered highlight clip %s [%.2fs..%.2fs]", output_path.name, start, end)
                return output_path
            last_err = proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}"
        except (subprocess.SubprocessError, OSError) as exc:
            last_err = str(exc)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

        logger.warning(
            "ffmpeg attempt %d/%d failed for %s: %s",
            attempt + 1,
            retries,
            input_path.name,
            last_err,
        )
        if attempt + 1 < retries:
            time.sleep(backoff * (2**attempt))

    raise RuntimeError(f"ffmpeg failed after {retries} attempts for {input_path.name}: {last_err}")


def check_ram_headroom(
    cfg: dict[str, Any] | None = None,
    *,
    min_free_mb: int = 800,
    meminfo_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Read MemAvailable from /proc/meminfo and refuse a heavy job under min_free_mb MB free."""
    mem = meminfo_override if meminfo_override is not None else read_meminfo()
    avail_mb = int(mem.get("available_mb", 0))
    if avail_mb < min_free_mb:
        raise LowMemoryError(
            f"Available RAM ({avail_mb} MB) is below {min_free_mb} MB floor; refusing heavy job."
        )
    return {"ok": True, "available_mb": avail_mb, "threshold_mb": min_free_mb, "meminfo": mem}


def process_clip(
    video_path: Path,
    cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
    *,
    ram_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run full local clip highlight pipeline (probe -> transcribe -> pick window -> cut)."""
    config = cfg or load_config()
    ensure_runtime_dirs(config, include_clips=True)
    log = logger or setup_logger("jarvis.clipper", get_path(config, "logs_dir") / "clipper.log")
    assert_not_stopped(config, "process_clip")
    check_ram_headroom(config, meminfo_override=ram_override)

    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")

    info = probe_video(src)
    transcribe_meta: dict[str, Any] = {}
    segments, whisper_model = transcribe_video(
        src,
        config,
        log,
        has_audio=info.has_audio,
        meta_out=transcribe_meta,
    )
    if transcribe_meta.get("skipped"):
        gate_label = str(transcribe_meta.get("gate") or "skipped")
        return {
            "status": gate_label,
            "gate": gate_label,
            "skipped": True,
            "input": str(src),
            "output": None,
            "output_paths": [],
            "duration": round(info.duration, 2),
            "whisper_model": whisper_model,
            "detected_language": transcribe_meta.get("detected_language"),
            "language_probability": transcribe_meta.get("language_probability"),
            "reason": transcribe_meta.get("skip_reason"),
            "transcript_segments": 0,
            "segments": [],
        }

    selection = choose_highlight_window(segments, info.duration, config, log)

    suffix = str(config.get("clips", {}).get("highlight_suffix", "-highlight"))
    drafts_dir = get_path(config, "clips_drafts")
    out_path = drafts_dir / f"{src.stem}{suffix}.mp4"

    cut_vertical_highlight(
        src,
        out_path,
        selection["start"],
        selection["end"],
        info.has_audio,
        config,
        log,
    )

    return {
        "status": "ok",
        "gate": transcribe_meta.get("gate", "passed"),
        "skipped": False,
        "input": str(src),
        "output": str(out_path),
        "output_paths": [str(out_path)],
        "duration": round(info.duration, 2),
        "start": selection["start"],
        "end": selection["end"],
        "selection_source": selection["source"],
        "selection_reason": selection["reason"],
        "brain_model": selection["model"],
        "whisper_model": whisper_model,
        "detected_language": transcribe_meta.get("detected_language"),
        "language_probability": transcribe_meta.get("language_probability"),
        "transcript_segments": len(segments),
        "segments": segments,
    }


def publish_clip(
    clip_path: Path,
    *,
    platform: str = "youtube_shorts",
    caption: str = "",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Approval-gated wrapper for posting a rendered clip publicly.

    Cutting clips locally via process_clip() is NOT gated, while posting a clip
    anywhere ALWAYS requires manual approval in approvals/approved/.
    """
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = setup_logger("jarvis.clipper", get_path(config, "logs_dir") / "clipper.log")
    resolved = Path(clip_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Clip to publish not found: {resolved}")

    payload = {
        "clip_path": str(resolved),
        "platform": platform,
        "caption": caption,
    }
    decision = require_or_queue(
        action_type="post_public",
        source="jarvis.clipper",
        description=f"Publish vertical highlight clip '{resolved.name}' to {platform}",
        payload=payload,
        match_key="clip_path",
        cfg=config,
    )
    if not decision.approved:
        log.info(
            "Clip post gated pending manual approval: %s -> %s",
            resolved.name,
            decision.pending_file,
        )
        return {
            "posted": False,
            "status": "pending_approval",
            "pending_file": str(decision.pending_file),
            "message": "Action halted. Move the JSON file into approvals/approved/ to approve.",
        }

    # No automated social-media login/posting connector is enabled by safety policy.
    mark_approved_executed(
        decision.approved_file,
        note="User-approved; upload connector intentionally disabled for manual posting safety.",
    )
    log.info("Approved clip post verified (%s); ready for manual upload.", decision.approved_file)
    return {
        "posted": False,
        "status": "approved_no_connector",
        "approved_file": str(decision.approved_file),
        "message": "Approval verified. Upload manually or connect an authorized uploader.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process one video or batch of inbox videos into vertical highlight clips.")
    parser.add_argument("video", nargs="?", type=Path, help="Path to input MP4 file")
    parser.add_argument("--batch", action="store_true", help="Process every MP4 in clips_inbox in one isolated batch")
    parser.add_argument("--queue-post", type=Path, help="Queue an approval request to post a rendered clip.")
    parser.add_argument("--platform", type=str, default="youtube_shorts", help="Target platform for --queue-post.")
    parser.add_argument("--caption", type=str, default="", help="Optional caption for --queue-post.")
    args = parser.parse_args(argv)

    if args.batch:
        from jarvis.clip_batch import run_clip_batch

        result = run_clip_batch()
        print(json.dumps(result, indent=2))
        return 0

    if args.queue_post:
        result = publish_clip(args.queue_post, platform=args.platform, caption=args.caption)
        print(json.dumps(result, indent=2))
        return 0

    if not args.video:
        parser.error("Provide a video path, --batch, or --queue-post <clip_path>.")

    result = process_clip(args.video)
    print(json.dumps(result, indent=2))
    return 0


# Groq ASR opt-in, see jarvis/asr_groq.py
try:
    from jarvis.asr_groq import wrap as _wrap
except Exception:
    _wrap = None
if _wrap is not None and __import__("os").path.exists(str(get_user_home() / "jarvis" / ".asr_groq")):
    transcribe_video = _wrap(transcribe_video)


if __name__ == "__main__":
    raise SystemExit(main())

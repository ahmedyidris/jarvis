"""ASS subtitle generation, ffmpeg burn-in, and verification frame checks."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any
import zlib

from jarvis.clipper import probe_video

SAFE_TOP_PX = 128
SAFE_BOTTOM_PX = 1024
DEFAULT_WIDTH = 720
DEFAULT_HEIGHT = 1280


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cs."""
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100.0))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    """Escape characters that have special meaning inside ASS dialogue lines."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", " ")
        .strip()
    )


def _group_words_into_phrases(
    words: list[dict[str, Any]],
    window_start: float,
    window_end: float,
    *,
    max_words: int = 4,
    max_chars: int = 32,
) -> list[dict[str, Any]]:
    """Convert word timestamps inside [window_start, window_end] into display phrases."""
    clip_len = max(0.1, round(window_end - window_start, 3))
    clipped: list[dict[str, Any]] = []
    for item in words:
        token = str(item.get("word") or item.get("text") or "").strip()
        if not token:
            continue
        try:
            rel_start = float(item["start"]) - window_start
            rel_end = float(item["end"]) - window_start
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(rel_start) and math.isfinite(rel_end)):
            continue
        if rel_end <= 0.0 or rel_start >= clip_len:
            continue
        rel_start = max(0.0, rel_start)
        rel_end = min(clip_len, max(rel_start + 0.08, rel_end))
        clipped.append({"word": token, "start": rel_start, "end": rel_end})

    if not clipped:
        return []

    phrases: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf, buf_chars
        if not buf:
            return
        phrases.append(
            {
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": " ".join(w["word"] for w in buf),
            }
        )
        buf = []
        buf_chars = 0

    for w in clipped:
        tok = w["word"]
        projected = buf_chars + (1 if buf else 0) + len(tok)
        if buf and (len(buf) >= max_words or projected > max_chars):
            _flush()
        buf.append(w)
        buf_chars += (1 if len(buf) > 1 else 0) + len(tok)
        if tok.rstrip("\"'”’)]").endswith((".", "!", "?", ",", ";", ":")) and len(buf) >= 2:
            _flush()
    _flush()

    for idx in range(len(phrases) - 1):
        gap = phrases[idx + 1]["start"] - phrases[idx]["end"]
        if gap < 0.0:
            phrases[idx]["end"] = phrases[idx + 1]["start"]
        elif gap <= 0.20:
            phrases[idx]["end"] = phrases[idx + 1]["start"]
        phrases[idx]["end"] = max(phrases[idx]["start"] + 0.08, min(phrases[idx]["end"], phrases[idx + 1]["start"]))

    if phrases:
        phrases[-1]["end"] = min(clip_len, max(phrases[-1]["start"] + 0.12, phrases[-1]["end"]))

    return phrases


def build_ass_subtitles(
    words: list[dict[str, Any]],
    window_start: float,
    window_end: float,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    words_per_phrase: int = 4,
) -> tuple[str, int]:
    """Generate ASS subtitle script centered in safe band (y strictly inside 128..1024)."""
    font_size = max(42, int(round(width * 0.072)))
    margin_lr = max(40, int(round(width * 0.08)))
    safe_y = int(round(height * 0.5))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H0000FFFF,"
                f"&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,5,"
                f"{margin_lr},{margin_lr},40,1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    phrases = _group_words_into_phrases(
        words,
        window_start,
        window_end,
        max_words=words_per_phrase,
    )

    dialogue_lines: list[str] = []
    pos_x = width // 2
    for ph in phrases:
        txt = _escape_ass_text(ph["text"])
        if not txt:
            continue
        start_str = _format_ass_time(ph["start"])
        end_str = _format_ass_time(ph["end"])
        dialogue_lines.append(
            f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{{\\an5\\pos({pos_x},{safe_y})}}{txt}"
        )

    full_ass = header + ("\n" + "\n".join(dialogue_lines) if dialogue_lines else "") + "\n"
    return full_ass, len(dialogue_lines)


def burn_captions_ass(
    video_path: Path,
    ass_text: str,
    cfg: dict[str, Any],
    logger: logging.Logger,
    *,
    output_path: Path | None = None,
) -> Path:
    """Burn ASS subtitles into video_path atomically via ffmpeg libass filter."""
    clips_cfg = cfg.get("clips", {})
    vcodec = str(clips_cfg.get("video_codec", "libx264"))
    preset = str(clips_cfg.get("preset", "veryfast"))
    crf = str(clips_cfg.get("crf", 23))
    pix_fmt = str(clips_cfg.get("pix_fmt", "yuv420p"))

    src = Path(video_path).resolve()
    dest = Path(output_path or src).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    vinfo = probe_video(src)

    with tempfile.TemporaryDirectory(prefix="jarvis_ass_") as tmp_dir:
        ass_file = Path(tmp_dir) / "captions.ass"
        ass_file.write_text(ass_text, encoding="utf-8")
        temp_out = dest.with_name(f".{dest.stem}.cap.{os.getpid()}.mp4")
        if temp_out.exists():
            temp_out.unlink()

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            "ass=captions.ass",
            "-c:v",
            vcodec,
            "-preset",
            preset,
            "-crf",
            crf,
            "-pix_fmt",
            pix_fmt,
        ]
        if vinfo.has_audio:
            cmd.extend(["-c:a", "copy"])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(temp_out)])

        proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True)
        if proc.returncode != 0 or not temp_out.is_file() or temp_out.stat().st_size == 0:
            if temp_out.exists():
                temp_out.unlink()
            raise RuntimeError(f"ffmpeg subtitle burn-in failed (rc={proc.returncode}): {proc.stderr.strip()}")
        os.replace(temp_out, dest)

    logger.info("Burned ASS captions into %s", dest.name)
    return dest


def extract_verification_frame(
    video_path: Path,
    output_png: Path | None = None,
    *,
    timestamp_s: float | None = None,
) -> Path:
    """Extract a mid-clip PNG frame from video_path for subtitle legibility and safe-zone check."""
    src = Path(video_path).resolve()
    png_dest = Path(output_png or src.with_suffix(".verify.png")).resolve()
    png_dest.parent.mkdir(parents=True, exist_ok=True)

    if timestamp_s is None:
        vinfo = probe_video(src)
        seek_s = max(0.0, round(vinfo.duration * 0.5, 3))
    else:
        seek_s = max(0.0, round(float(timestamp_s), 3))

    temp_png = png_dest.with_name(f".{png_dest.stem}.{os.getpid()}.png")
    if temp_png.exists():
        temp_png.unlink()

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{seek_s:.3f}",
        "-i",
        str(src),
        "-frames:v",
        "1",
        "-f",
        "image2",
        str(temp_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not temp_png.is_file() or temp_png.stat().st_size == 0:
        if temp_png.exists():
            temp_png.unlink()
        raise RuntimeError(f"ffmpeg PNG extraction failed (rc={proc.returncode}): {proc.stderr.strip()}")
    os.replace(temp_png, png_dest)
    return png_dest


def inspect_png_bright_pixel_bands(
    png_path: Path,
    *,
    bright_threshold: int = 210,
    safe_top_px: int = SAFE_TOP_PX,
    safe_bottom_px: int = SAFE_BOTTOM_PX,
) -> dict[str, Any]:
    """Decode an 8-bit RGB PNG using stdlib only and count bright pixels by vertical band."""
    data = Path(png_path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {png_path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk_data)
        elif ctype == b"IDAT":
            idat_chunks.append(chunk_data)
        elif ctype == b"IEND":
            break

    if bit_depth != 8 or color_type != 2:
        raise ValueError(f"Expected 8-bit RGB PNG, got bit_depth={bit_depth}, color_type={color_type}")

    raw = zlib.decompress(b"".join(idat_chunks))
    bpp = 3
    stride = width * bpp
    rows: list[bytes] = []
    prev = bytes(stride)
    offset = 0

    def _paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        if pb <= pc:
            return b
        return c

    for _ in range(height):
        filt = raw[offset]
        offset += 1
        scan = bytearray(raw[offset : offset + stride])
        offset += stride
        recon = bytearray(stride)
        if filt == 0:
            recon[:] = scan
        elif filt == 1:
            for x in range(stride):
                left = recon[x - bpp] if x >= bpp else 0
                recon[x] = (scan[x] + left) & 0xFF
        elif filt == 2:
            for x in range(stride):
                recon[x] = (scan[x] + prev[x]) & 0xFF
        elif filt == 3:
            for x in range(stride):
                left = recon[x - bpp] if x >= bpp else 0
                recon[x] = (scan[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif filt == 4:
            for x in range(stride):
                left = recon[x - bpp] if x >= bpp else 0
                up = prev[x]
                up_left = prev[x - bpp] if x >= bpp else 0
                recon[x] = (scan[x] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {filt}")
        rows.append(bytes(recon))
        prev = bytes(recon)

    top_unsafe = 0
    safe_band = 0
    bottom_unsafe = 0
    for y, row in enumerate(rows):
        row_count = 0
        for x in range(0, stride, 3):
            if row[x] >= bright_threshold and row[x + 1] >= bright_threshold and row[x + 2] >= bright_threshold:
                row_count += 1
        if y <= safe_top_px:
            top_unsafe += row_count
        elif y < safe_bottom_px:
            safe_band += row_count
        else:
            bottom_unsafe += row_count

    return {
        "width": width,
        "height": height,
        "top_unsafe_bright_px": top_unsafe,
        "safe_band_bright_px": safe_band,
        "bottom_unsafe_bright_px": bottom_unsafe,
    }


def render_window_captions(
    video_path: Path,
    window: dict[str, Any],
    cfg: dict[str, Any],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Build ASS subtitles for a rendered window, burn them in, and extract mid-clip PNG."""
    clips_cfg = cfg.get("clips", {})
    width = int(clips_cfg.get("output_width", DEFAULT_WIDTH))
    height = int(clips_cfg.get("output_height", DEFAULT_HEIGHT))
    words = window.get("words") or []
    start_s = float(window["start"])
    end_s = float(window["end"])

    if not words:
        return {"events": 0, "burned": False, "verification_png": None}

    ass_text, event_count = build_ass_subtitles(words, start_s, end_s, width=width, height=height)
    if event_count == 0:
        return {"events": 0, "burned": False, "verification_png": None}

    burn_captions_ass(video_path, ass_text, cfg, logger)

    # Pick midpoint of the dialogue event closest to clip midpoint so verification PNG always shows active caption text.
    phrases = _group_words_into_phrases(words, start_s, end_s)
    clip_mid = max(0.0, (end_s - start_s) * 0.5)
    sample_t = clip_mid
    if phrases:
        closest = min(phrases, key=lambda p: abs(((p["start"] + p["end"]) * 0.5) - clip_mid))
        sample_t = (closest["start"] + closest["end"]) * 0.5

    png_path = extract_verification_frame(video_path, timestamp_s=sample_t)
    return {
        "events": event_count,
        "burned": True,
        "verification_png": str(png_path),
        "sample_timestamp_s": round(sample_t, 3),
    }


def compute_word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute case/punctuation-normalized Word Error Rate (WER) via Levenshtein edit distance."""
    norm = lambda text: re.findall(r"[a-z0-9']+", text.lower())
    ref = norm(reference)
    hyp = norm(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    prev_row = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i]
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(curr[j - 1] + 1, prev_row[j] + 1, prev_row[j - 1] + cost))
        prev_row = curr
    return round(prev_row[-1] / len(ref), 4)

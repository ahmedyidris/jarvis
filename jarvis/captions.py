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
MIN_SIDE_EDGE_PX = 8
CAPTION_MARGIN_LR_PX = 40
CAPTION_MARGIN_BOTTOM_PX = 310
DEFAULT_MAX_FONT_SIZE = 46
DEFAULT_MIN_FONT_SIZE = 24
DEFAULT_FIT_GROUP_FONT_SIZE = 34
MIN_SAFE_INK_PX = 40
DIFF_CHANNEL_SUM_THRESHOLD = 110
DEFAULT_WIDTH = 720
DEFAULT_HEIGHT = 1280

# Per-character advance ratios (width / font_size) calibrated for DejaVu Sans Bold with Margin/Outline slack.
_CHAR_EM_ADVANCES: dict[str, float] = {
    " ": 0.34,
    "!": 0.40,
    '"': 0.50,
    "'": 0.30,
    ",": 0.34,
    "-": 0.42,
    ".": 0.34,
    ":": 0.36,
    ";": 0.36,
    "?": 0.54,
    "I": 0.38,
    "J": 0.42,
    "L": 0.62,
    "M": 1.00,
    "W": 1.08,
    "i": 0.34,
    "j": 0.36,
    "l": 0.34,
    "f": 0.42,
    "r": 0.46,
    "t": 0.44,
    "m": 1.00,
    "w": 0.88,
}


def _char_em_width(ch: str) -> float:
    if ch in _CHAR_EM_ADVANCES:
        return _CHAR_EM_ADVANCES[ch]
    if "A" <= ch <= "Z":
        if ch in ("G", "O", "Q", "D", "C"):
            return 0.82
        if ch in ("F", "P", "E", "T", "Z", "S"):
            return 0.68
        return 0.78
    if "0" <= ch <= "9":
        return 0.66
    return 0.64


def estimate_line_width_px(
    line: str,
    font_size: int | float,
    *,
    outline_px: int = 4,
    shadow_px: int = 2,
) -> float:
    """Estimate rendered width in pixels for DejaVu Sans Bold including outline and shadow."""
    if not line:
        return 0.0
    em_sum = sum(_char_em_width(ch) for ch in line)
    return (em_sum * float(font_size) * 1.06) + (2.0 * outline_px) + float(shadow_px)


def fit_phrase_to_two_lines(
    text: str,
    *,
    width: int = DEFAULT_WIDTH,
    margin_px: int = CAPTION_MARGIN_LR_PX,
    max_font_size: int = DEFAULT_MAX_FONT_SIZE,
    min_font_size: int = DEFAULT_MIN_FONT_SIZE,
    outline_px: int = 4,
    shadow_px: int = 2,
) -> tuple[list[str], int]:
    """Wrap phrase into <=2 balanced lines and pick largest font_size fitting inside width - 2*margin_px."""
    tokens = [tok for tok in text.split() if tok]
    if not tokens:
        return [], max_font_size

    max_line_px = max(120.0, float(width - (2 * margin_px)))
    one_line = " ".join(tokens)

    # Compute the most balanced two-line split if multiple words exist.
    best_two_lines = [one_line]
    if len(tokens) > 1:
        best_score = float("inf")
        for split_idx in range(1, len(tokens)):
            l1 = " ".join(tokens[:split_idx])
            l2 = " ".join(tokens[split_idx:])
            w1 = estimate_line_width_px(l1, 100.0, outline_px=0, shadow_px=0)
            w2 = estimate_line_width_px(l2, 100.0, outline_px=0, shadow_px=0)
            widest = max(w1, w2)
            imbalance = abs(w1 - w2) * 0.15
            score = widest + imbalance
            if score < best_score:
                best_score = score
                best_two_lines = [l1, l2]

    # Prefer 1 line only when it fits comfortably at full max_font_size.
    if estimate_line_width_px(one_line, max_font_size, outline_px=outline_px, shadow_px=shadow_px) <= max_line_px:
        return [one_line], max_font_size

    candidate_lines = best_two_lines if len(tokens) > 1 else [one_line]
    for fs in range(max_font_size, min_font_size - 1, -1):
        widest_px = max(
            estimate_line_width_px(ln, fs, outline_px=outline_px, shadow_px=shadow_px)
            for ln in candidate_lines
        )
        if widest_px <= max_line_px:
            return candidate_lines, fs

    return candidate_lines, min_font_size


class CaptionVerificationError(RuntimeError):
    """Raised when burned caption frame verification detects missing, clipped, or unsafe-zone ink."""

    def __init__(self, reason: str, metrics: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.metrics = metrics or {}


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
    max_words: int = 6,
    width: int = DEFAULT_WIDTH,
    margin_px: int = CAPTION_MARGIN_LR_PX,
    min_group_font_size: int = DEFAULT_FIT_GROUP_FONT_SIZE,
) -> list[dict[str, Any]]:
    """Convert word timestamps inside [window_start, window_end] into width-fitted <=2-line phrases."""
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
    max_line_px = max(120.0, float(width - (2 * margin_px)))

    def _fits_buf(cand_words: list[dict[str, Any]]) -> bool:
        lines, fs = fit_phrase_to_two_lines(
            " ".join(x["word"] for x in cand_words),
            width=width,
            margin_px=margin_px,
            min_font_size=min_group_font_size,
        )
        if not lines or len(lines) > 2:
            return False
        widest = max(estimate_line_width_px(ln, fs) for ln in lines)
        return fs >= min_group_font_size and widest <= max_line_px

    def _flush() -> None:
        nonlocal buf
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

    for w in clipped:
        tok = w["word"]
        cand = buf + [w]
        if buf and (len(cand) > max_words or not _fits_buf(cand)):
            _flush()
        buf.append(w)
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
    margin_lr: int = CAPTION_MARGIN_LR_PX,
    words_per_phrase: int = 6,
) -> tuple[str, int]:
    """Generate ASS subtitle script wrapped to <=2 lines, fitted inside horizontal margins."""
    max_font = max(32, min(DEFAULT_MAX_FONT_SIZE, int(round(width * 0.064))))
    min_font = DEFAULT_MIN_FONT_SIZE

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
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
                f"Style: Default,DejaVu Sans,{max_font},&H00FFFFFF,&H0000FFFF,"
                f"&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,"
                f"{margin_lr},{margin_lr},{CAPTION_MARGIN_BOTTOM_PX},1"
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
        width=width,
        margin_px=margin_lr,
    )

    dialogue_lines: list[str] = []
    for ph in phrases:
        lines, fs = fit_phrase_to_two_lines(
            ph["text"],
            width=width,
            margin_px=margin_lr,
            max_font_size=max_font,
            min_font_size=min_font,
        )
        escaped_lines = [_escape_ass_text(ln) for ln in lines if _escape_ass_text(ln)]
        if not escaped_lines:
            continue
        rendered_text = r"\N".join(escaped_lines[:2])
        start_str = _format_ass_time(ph["start"])
        end_str = _format_ass_time(ph["end"])
        prefix = f"{{\\fs{fs}}}" if fs != max_font else ""
        dialogue_lines.append(
            f"Dialogue: 0,{start_str},{end_str},Default,,{margin_lr},{margin_lr},{CAPTION_MARGIN_BOTTOM_PX},,{prefix}{rendered_text}"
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
        "-i",
        str(src),
        "-ss",
        f"{seek_s:.3f}",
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


def _decode_png_rgb(png_path: Path) -> tuple[int, int, list[bytes]]:
    """Decode an 8-bit RGB PNG using Python stdlib only."""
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

    return width, height, rows


def inspect_caption_frame_diff(
    before_png: Path,
    after_png: Path,
    *,
    diff_threshold: int = DIFF_CHANNEL_SUM_THRESHOLD,
    safe_top_px: int = SAFE_TOP_PX,
    safe_bottom_px: int = SAFE_BOTTOM_PX,
    min_side_edge_px: int = MIN_SIDE_EDGE_PX,
    min_safe_ink_px: int = MIN_SAFE_INK_PX,
) -> dict[str, Any]:
    """Compare before-burn and after-burn PNGs to locate caption ink and enforce safe bounds."""
    bw, bh, brows = _decode_png_rgb(before_png)
    aw, ah, arows = _decode_png_rgb(after_png)
    if (bw, bh) != (aw, ah):
        return {
            "passed": False,
            "failure_reason": f"Frame dimension mismatch before={bw}x{bh} vs after={aw}x{ah}",
            "width": aw,
            "height": ah,
            "safe_band_ink_px": 0,
            "top_band_ink_px": 0,
            "bottom_band_ink_px": 0,
            "min_ink_x": None,
            "max_ink_x": None,
            "min_ink_y": None,
            "max_ink_y": None,
            "left_margin_px": None,
            "right_margin_px": None,
        }

    top_ink = 0
    safe_ink = 0
    bottom_ink = 0
    min_x: int | None = None
    max_x: int | None = None
    min_y: int | None = None
    max_y: int | None = None

    for y in range(ah):
        brow = brows[y]
        arow = arows[y]
        if brow == arow:
            continue
        row_ink = 0
        row_min_x: int | None = None
        row_max_x: int | None = None
        for x in range(aw):
            idx = x * 3
            delta = (
                abs(arow[idx] - brow[idx])
                + abs(arow[idx + 1] - brow[idx + 1])
                + abs(arow[idx + 2] - brow[idx + 2])
            )
            if delta >= diff_threshold:
                row_ink += 1
                if row_min_x is None:
                    row_min_x = x
                row_max_x = x
        if row_ink == 0:
            continue
        if y <= safe_top_px:
            top_ink += row_ink
        elif y < safe_bottom_px:
            safe_ink += row_ink
        else:
            bottom_ink += row_ink
        if min_x is None or (row_min_x is not None and row_min_x < min_x):
            min_x = row_min_x
        if max_x is None or (row_max_x is not None and row_max_x > max_x):
            max_x = row_max_x
        if min_y is None:
            min_y = y
        max_y = y

    left_margin = min_x if min_x is not None else None
    right_margin = (aw - 1 - max_x) if max_x is not None else None

    failure_reason: str | None = None
    if top_ink > 0 or bottom_ink > 0:
        failure_reason = (
            f"Frame check failed: caption ink detected outside vertical safe zone "
            f"(top_ink={top_ink} px, bottom_ink={bottom_ink} px)"
        )
    elif safe_ink < min_safe_ink_px:
        failure_reason = (
            f"Frame check failed: caption band has insufficient ink "
            f"({safe_ink} px < {min_safe_ink_px} px required)"
        )
    elif min_x is not None and (min_x < min_side_edge_px or (aw - 1 - max_x) < min_side_edge_px):
        failure_reason = (
            f"Frame check failed: caption ink reached within {min_side_edge_px}px of horizontal edge "
            f"(min_x={min_x}, max_x={max_x}, left_margin={left_margin}px, right_margin={right_margin}px)"
        )

    return {
        "passed": failure_reason is None,
        "failure_reason": failure_reason,
        "width": aw,
        "height": ah,
        "safe_band_ink_px": safe_ink,
        "top_band_ink_px": top_ink,
        "bottom_band_ink_px": bottom_ink,
        "min_ink_x": min_x,
        "max_ink_x": max_x,
        "min_ink_y": min_y,
        "max_ink_y": max_y,
        "left_margin_px": left_margin,
        "right_margin_px": right_margin,
    }


def render_window_captions(
    video_path: Path,
    window: dict[str, Any],
    cfg: dict[str, Any],
    logger: logging.Logger,
    *,
    min_side_edge_px: int = MIN_SIDE_EDGE_PX,
) -> dict[str, Any]:
    """Build ASS subtitles, burn them into video_path, and enforce diff-based frame check."""
    clips_cfg = cfg.get("clips", {})
    width = int(clips_cfg.get("output_width", DEFAULT_WIDTH))
    height = int(clips_cfg.get("output_height", DEFAULT_HEIGHT))
    words = window.get("words") or []
    start_s = float(window["start"])
    end_s = float(window["end"])

    if not words:
        raise CaptionVerificationError("Frame check failed: window contains zero word timestamps for captions")

    ass_text, event_count = build_ass_subtitles(words, start_s, end_s, width=width, height=height)
    if event_count == 0:
        raise CaptionVerificationError("Frame check failed: ASS subtitle builder produced zero dialogue events")

    phrases = _group_words_into_phrases(words, start_s, end_s, width=width)
    clip_mid = max(0.0, (end_s - start_s) * 0.5)
    sample_t = clip_mid
    if phrases:
        closest = min(phrases, key=lambda p: abs(((p["start"] + p["end"]) * 0.5) - clip_mid))
        sample_t = (closest["start"] + closest["end"]) * 0.5

    out_png = Path(video_path).with_suffix(".verify.png")
    with tempfile.TemporaryDirectory(prefix="jarvis_frame_cmp_") as tmp_dir:
        before_png = Path(tmp_dir) / "before.png"
        control_video = Path(tmp_dir) / "control.mp4"
        control_ass, _ = build_ass_subtitles([], start_s, end_s, width=width, height=height)
        burn_captions_ass(video_path, control_ass, cfg, logger, output_path=control_video)
        extract_verification_frame(control_video, before_png, timestamp_s=sample_t)
        burn_captions_ass(video_path, ass_text, cfg, logger)
        after_png = extract_verification_frame(video_path, out_png, timestamp_s=sample_t)
        diff_res = inspect_caption_frame_diff(
            before_png,
            after_png,
            min_side_edge_px=min_side_edge_px,
        )

    if not diff_res["passed"]:
        if out_png.exists():
            out_png.unlink()
        raise CaptionVerificationError(str(diff_res["failure_reason"]), diff_res)

    return {
        "events": event_count,
        "burned": True,
        "passed": True,
        "verification_png": str(out_png),
        "sample_timestamp_s": round(sample_t, 3),
        "frame_check": diff_res,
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

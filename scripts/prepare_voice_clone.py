#!/usr/bin/env python3
"""Convert and normalize Egyptian Arabic voice clips into a clean 24kHz mono ref.wav for Chatterbox."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

SUPPORTED_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac"}
TARGET_SR = 24000


def _convert_with_ffmpeg(src: Path, dst_wav: Path, trim_silence: bool) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    filters = [
        "highpass=f=70",
        "lowpass=f=10500",
    ]
    if trim_silence:
        filters.append(
            "silenceremove=start_periods=1:start_duration=0.15:start_threshold=-42dB:"
            "stop_periods=-1:stop_duration=0.35:stop_threshold=-42dB"
        )
    filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-af",
        ",".join(filters),
        "-ar",
        str(TARGET_SR),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44


def _load_fallback_wav(src: Path) -> np.ndarray:
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != TARGET_SR and len(mono) > 1:
        old_x = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        new_len = max(1, int(round(len(mono) * (TARGET_SR / float(sr)))))
        new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        mono = np.interp(new_x, old_x, mono).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 1e-6:
        mono = (mono / peak) * 0.891  # ~ -1.0 dBFS
    return mono.astype(np.float32)


def build_reference_wav(
    samples_dir: Path,
    output_wav: Path,
    *,
    max_seconds: float = 35.0,
    trim_silence: bool = True,
) -> dict[str, object]:
    samples_dir = samples_dir.expanduser().resolve()
    output_wav = output_wav.expanduser().resolve()
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    clips = sorted(
        p
        for p in samples_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTS
        and p.resolve() != output_wav
    )
    if not clips:
        raise FileNotFoundError(
            f"No audio recordings found in {samples_dir} (supported: {', '.join(sorted(SUPPORTED_EXTS))})"
        )

    chunks: list[np.ndarray] = []
    gap = np.zeros(int(0.25 * TARGET_SR), dtype=np.float32)
    used_files: list[str] = []

    with tempfile.TemporaryDirectory(prefix="jarvis_voice_prep_") as tmp:
        tmp_dir = Path(tmp)
        for idx, clip in enumerate(clips):
            norm_wav = tmp_dir / f"clip_{idx:03d}.wav"
            if _convert_with_ffmpeg(clip, norm_wav, trim_silence=trim_silence):
                arr, _ = sf.read(str(norm_wav), dtype="float32")
            elif clip.suffix.lower() in {".wav", ".flac", ".ogg"}:
                arr = _load_fallback_wav(clip)
            else:
                print(f"Skipping {clip.name}: ffmpeg required for {clip.suffix}", file=sys.stderr)
                continue

            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if len(arr) < int(0.4 * TARGET_SR):
                print(f"Skipping {clip.name}: clip too short (< 0.4s)", file=sys.stderr)
                continue

            if chunks:
                chunks.append(gap)
            chunks.append(arr.astype(np.float32))
            used_files.append(clip.name)

    if not chunks:
        raise RuntimeError("No usable speech segments remained after conversion/trimming.")

    merged = np.concatenate(chunks)
    max_samples = int(max_seconds * TARGET_SR)
    if max_samples > 0 and len(merged) > max_samples:
        merged = merged[:max_samples]

    # Final peak safety check (-1 dBFS)
    peak = float(np.max(np.abs(merged)))
    if peak > 0.92:
        merged = (merged / peak) * 0.891

    sf.write(str(output_wav), merged, TARGET_SR, subtype="PCM_16", format="WAV")
    duration_sec = round(len(merged) / float(TARGET_SR), 2)
    return {
        "ok": True,
        "output": str(output_wav),
        "sample_rate": TARGET_SR,
        "channels": 1,
        "duration_sec": duration_sec,
        "clips_used": used_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 24kHz mono ref.wav for Chatterbox voice cloning.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path.home() / "jarvis" / "voices" / "ahmed",
        help="Directory containing input voice recordings (default: ~/jarvis/voices/ahmed)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "jarvis" / "voices" / "ahmed" / "ref.wav",
        help="Destination 24kHz mono WAV path (default: ~/jarvis/voices/ahmed/ref.wav)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=35.0,
        help="Maximum output duration in seconds (default: 35.0)",
    )
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="Disable leading/trailing/long-pause silence trimming",
    )
    args = parser.parse_args()

    try:
        res = build_reference_wav(
            args.samples_dir,
            args.output,
            max_seconds=args.max_seconds,
            trim_silence=not args.no_trim,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Built {res['output']} ({res['duration_sec']}s, 24kHz mono PCM_16) "
        f"from {len(res['clips_used'])} clip(s): {', '.join(res['clips_used'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

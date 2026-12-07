"""Reproducible synthetic speech end-to-end benchmark for the Jarvis clip pipeline."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import wave

import jarvis.clip_batch as clip_batch
from jarvis.captions import compute_word_error_rate
from jarvis.clipper import probe_video, transcribe_video
from jarvis.config import load_config
from jarvis.voice import synthesize_speech


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _run_child_batch(work_dir: Path, src_mp4: Path, ram_override: dict[str, int] | None = None) -> dict[str, Any]:
    """Run batch processing in an isolated workspace and capture timing, transcript, and peak RSS."""
    cfg = copy.deepcopy(load_config())
    inbox = work_dir / "inbox"
    drafts = work_dir / "drafts"
    done = work_dir / "done"
    data_dir = work_dir / "data"
    logs_dir = work_dir / "logs"
    for d in (inbox, drafts, done, data_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg["paths"]["jarvis_home"] = str(work_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": work_dir,
        "clips_inbox": inbox,
        "clips_drafts": drafts,
        "clips_done": done,
        "data_dir": data_dir,
        "logs_dir": logs_dir,
        "approvals_pending_dir": work_dir / "approvals" / "pending",
        "approvals_approved_dir": work_dir / "approvals" / "approved",
        "stop_file": work_dir / "STOP",
    }

    target_in = inbox / src_mp4.name
    if src_mp4.resolve() != target_in.resolve():
        shutil.copy2(src_mp4, target_in)

    vinfo = probe_video(target_in)
    recorded: dict[str, Any] = {}
    orig_transcribe = clip_batch.transcribe_video

    def _timed_transcribe(video_path: Path, c: dict[str, Any], log: Any, *, has_audio: bool = True, meta_out: dict[str, Any] | None = None):
        t0 = time.monotonic()
        segs, model_name = orig_transcribe(video_path, c, log, has_audio=has_audio, meta_out=meta_out)
        dt = time.monotonic() - t0
        recorded["transcribe_seconds"] = round(dt, 4)
        recorded["hypothesis_text"] = " ".join(s.get("text", "") for s in segs).strip()
        recorded["model_used"] = model_name
        return segs, model_name

    t_batch_0 = time.monotonic()
    clip_batch.transcribe_video = _timed_transcribe
    try:
        manifest = clip_batch.run_clip_batch(
            cfg,
            inbox_dir=inbox,
            drafts_dir=drafts,
            done_dir=done,
            data_dir=data_dir,
            ram_override=ram_override,
        )
    finally:
        clip_batch.transcribe_video = orig_transcribe

    batch_wall_s = round(time.monotonic() - t_batch_0, 3)
    if resource is not None:
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    else:
        peak_rss_mb = 0.0
    entry = (manifest.get("entries") or [{}])[0]
    t_sec = float(recorded.get("transcribe_seconds") or 0.0)
    rtf = round(t_sec / max(0.1, vinfo.duration), 4)

    return {
        "video_duration_s": round(vinfo.duration, 3),
        "transcribe_seconds": round(t_sec, 3),
        "batch_wall_seconds": batch_wall_s,
        "rtf": rtf,
        "model_used": recorded.get("model_used"),
        "detected_language": entry.get("language"),
        "language_probability": entry.get("probability"),
        "gate": entry.get("gate"),
        "segments_produced": entry.get("segments_produced", 0),
        "caption_events": entry.get("caption_events", 0),
        "frame_checks": entry.get("frame_checks") or [],
        "peak_rss_mb": peak_rss_mb,
        "hypothesis_text": str(recorded.get("hypothesis_text") or ""),
        "outputs_produced": manifest.get("outputs_produced", 0),
        "error": entry.get("error") or entry.get("reason"),
    }


def _invoke_isolated_batch_subprocess(work_dir: Path, src_mp4: Path, ram_override: dict[str, int] | None = None) -> dict[str, Any]:
    """Run batch in a fresh Python interpreter so ru_maxrss reflects standalone clip batching."""
    cmd = [
        sys.executable,
        "-m",
        "jarvis.benchmark_clips",
        "--child-work-dir",
        str(work_dir),
        "--child-input",
        str(src_mp4),
    ]
    if ram_override is not None:
        cmd.extend(["--ram-available-mb", str(int(ram_override.get("available_mb", 4096)))])
    proc = subprocess.run(cmd, cwd=str(_default_repo_root()), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark child batch failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout.strip())


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format reproducible E2E synthetic speech benchmark results as Markdown."""
    fc_list = report.get("frame_checks") or []
    fc = fc_list[0] if fc_list else {}
    repro_cmd = report.get("reproduce_command", "/home/ahmedyidris/venv-ai/bin/python3 -m jarvis.benchmark_clips")

    lines = [
        "# Jarvis Clip Pipeline Reproducible Synthetic Benchmark",
        "",
        f"Generated: `{report.get('generated_at')}` | Commit: `{report.get('git_head', 'unknown')}` | Python: `{report.get('python_version', sys.version.split()[0])}`",
        "",
        "Reproduce from repo root:",
        "",
        "```bash",
        repro_cmd,
        "```",
        "",
        "## Benchmark Metrics",
        "",
        "| Metric | Measured Value | Notes |",
        "|---|---:|---|",
        f"| Input script | `{report.get('script_relpath')}` | {report.get('reference_words', 0)} words |",
        f"| TTS synthesis | `{report.get('tts_engine')}` (`{report.get('tts_voice')}`) | {report.get('wav_duration_s')}s WAV -> 720x1280 solid-color MP4 |",
        f"| ASR model | `{report.get('model_used')}` (`cpu`, `int8`, `RLIMIT_DATA=3072 MB`) | `whisper` inside standalone batch child |",
        f"| Gate result | `{report.get('gate')}` | `language={report.get('detected_language')}`, `prob={report.get('language_probability')}` |",
        f"| Word Error Rate (WER) | `{report.get('wer')}` | Clean synthetic speech baseline (`< 0.15` target) |",
        f"| Transcription time / RTF | `{report.get('transcribe_seconds')}s` / `{report.get('rtf')}` | Over `{report.get('video_duration_s')}s` audio |",
        f"| Full batch wall time | `{report.get('batch_wall_seconds')}s` | Cut + ASS wrap/fit + burn + frame diff check |",
        f"| Standalone peak RSS | `{report.get('peak_rss_mb')} MB` | `resource.getrusage(RUSAGE_SELF).ru_maxrss` |",
        f"| Frame diff check passed | `{fc.get('passed')}` | `safe_ink={fc.get('safe_band_ink_px')}px`, `top={fc.get('top_band_ink_px')}px`, `bottom={fc.get('bottom_band_ink_px')}px` |",
        f"| Caption horizontal margins | `L={fc.get('left_margin_px')}px`, `R={fc.get('right_margin_px')}px` | `min_x={fc.get('min_ink_x')}`, `max_x={fc.get('max_ink_x')}` (`>= 40px` target) |",
        "",
        "## Caveat",
        "",
        "This artifact validates deterministic end-to-end execution on clean synthetic TTS speech (easiest acoustic input). Real camera/mic clips must still be validated separately via `./jarvis-clips-batch`.",
        "",
        "## Transcript Comparison",
        "",
        f"- **Reference**: {report.get('reference_text', '')}",
        f"- **Hypothesis**: {report.get('hypothesis_text', '')}",
        "",
    ]
    return "\n".join(lines)


def run_benchmark(
    *,
    repo_root: Path | None = None,
    output_doc: Path | None = None,
    synth_fn: Callable[..., dict[str, Any]] | None = None,
    batch_fn: Callable[..., dict[str, Any]] | None = None,
    ram_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Synthesize synthetic clip, run isolated batch pipeline end-to-end, and write docs/BENCHMARK.md."""
    root = (repo_root or _default_repo_root()).resolve()
    cfg = load_config()
    script_path = root / "data" / "test_assets" / "synthetic_speech_30s.txt"
    ref_text = script_path.read_text(encoding="utf-8").strip()

    with tempfile.TemporaryDirectory(prefix="jarvis_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)
        wav_path = tmp_dir / "synthetic_speech_30s.wav"
        tts_runner = synth_fn or synthesize_speech
        tts_res = tts_runner(ref_text, wav_path, cfg, language="en")
        if not tts_res.get("ok"):
            raise RuntimeError(f"Benchmark TTS failed: {tts_res}")

        with wave.open(str(wav_path), "rb") as wf:
            wav_dur = round(wf.getnframes() / float(wf.getframerate()), 3)

        src_mp4 = tmp_dir / "synthetic_speech_30s.mp4"
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x0f1b2e:s=720x1280:r=15:d={wav_dur + 0.4:.2f}",
            "-i",
            str(wav_path),
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "16000",
            str(src_mp4),
        ]
        mux_proc = subprocess.run(mux_cmd, capture_output=True, text=True, check=False)
        if mux_proc.returncode != 0 or not src_mp4.is_file():
            raise RuntimeError(f"Benchmark ffmpeg mux failed: {mux_proc.stderr.strip()}")

        batch_work = tmp_dir / "batch_run"
        batch_runner = batch_fn or _invoke_isolated_batch_subprocess
        batch_res = batch_runner(batch_work, src_mp4, ram_override)

    wer = compute_word_error_rate(ref_text, str(batch_res.get("hypothesis_text") or ""))
    git_head = "unknown"
    try:
        gp = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if gp.returncode == 0 and gp.stdout.strip():
            git_head = gp.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        pass

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "python_version": sys.version.split()[0],
        "script_relpath": "data/test_assets/synthetic_speech_30s.txt",
        "reference_words": len(ref_text.split()),
        "reference_text": ref_text,
        "tts_engine": tts_res.get("engine"),
        "tts_voice": tts_res.get("voice"),
        "wav_duration_s": wav_dur,
        "wer": wer,
        **batch_res,
    }

    doc_path = output_doc or (root / "docs" / "BENCHMARK.md")
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(format_benchmark_markdown(report), encoding="utf-8")
    report["benchmark_doc"] = str(doc_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible synthetic speech clip pipeline benchmark")
    parser.add_argument("--output", type=Path, default=None, help="Output markdown path (default: docs/BENCHMARK.md)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    parser.add_argument("--child-work-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-input", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--ram-available-mb", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_work_dir is not None and args.child_input is not None:
        ram_override = (
            {"total_mb": max(8192, args.ram_available_mb * 2), "available_mb": args.ram_available_mb}
            if args.ram_available_mb is not None
            else None
        )
        child_out = _run_child_batch(args.child_work_dir, args.child_input, ram_override=ram_override)
        print(json.dumps(child_out))
        return 0 if child_out.get("gate") == "passed" else 1

    res = run_benchmark(output_doc=args.output)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(Path(res["benchmark_doc"]).read_text(encoding="utf-8"))
    return 0 if res.get("gate") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

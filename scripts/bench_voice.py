"""Benchmark local faster-whisper models (tiny, base, base.en) on recorded speech."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

MODELS = ("tiny", "base", "base.en")
DEFAULT_AUDIO = "/tmp/me.wav"

_WORKER_CODE = textwrap.dedent(
    """
    import json
    import resource
    import sys
    import time
    from faster_whisper import WhisperModel

    model_name = sys.argv[1]
    audio_path = sys.argv[2]

    t_load_start = time.perf_counter()
    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )
    t_decode_start = time.perf_counter()
    segs, info = model.transcribe(
        audio_path,
        language="en",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        word_timestamps=True,
        beam_size=5,
    )
    seg_list = list(segs)
    t_decode_end = time.perf_counter()

    elapsed_s = round(t_decode_end - t_decode_start, 2)
    duration_s = float(getattr(info, "duration", 0.0) or 0.0)
    rtf = round((t_decode_end - t_decode_start) / duration_s, 3) if duration_s > 0 else 0.0
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    full_text = "".join(s.text for s in seg_list).strip()
    word_count = sum(len(s.words) if s.words else len(s.text.split()) for s in seg_list)
    lang = getattr(info, "language", None) or "unknown"
    lang_prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 2)

    print(
        json.dumps(
            {
                "model": model_name,
                "language": lang,
                "language_probability": lang_prob,
                "word_count": word_count,
                "elapsed_s": elapsed_s,
                "load_s": round(t_decode_start - t_load_start, 2),
                "rtf": rtf,
                "peak_rss_mb": peak_rss_mb,
                "text": full_text[:200],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    """
)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    audio_path = args[0] if args else DEFAULT_AUDIO
    models = tuple(args[1:]) if len(args) > 1 else MODELS

    if not Path(audio_path).is_file():
        print(f"ERROR: audio file not found: {audio_path}", file=sys.stderr, flush=True)
        return 1

    had_failure = False
    for model_name in models:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_CODE, model_name, audio_path],
            capture_output=True,
            text=True,
        )
        line = proc.stdout.strip()
        if proc.returncode == 0 and line:
            print(line, flush=True)
        else:
            had_failure = True
            err_tail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-400:]
            print(
                json.dumps(
                    {"model": model_name, "error": err_tail, "returncode": proc.returncode},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    return 1 if had_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())

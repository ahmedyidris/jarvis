# Jarvis Clip Pipeline Reproducible Synthetic Benchmark

Generated: `2026-12-05T20:52:29.530685+00:00` | Commit: `91984f8` | Python: `3.11.16`

Reproduce from repo root:

```bash
/home/ahmedyidris/venv-ai/bin/python3 -m jarvis.benchmark_clips
```

## Benchmark Metrics

| Metric | Measured Value | Notes |
|---|---:|---|
| Input script | `data/test_assets/synthetic_speech_30s.txt` | 69 words |
| TTS synthesis | `kokoro` (`af_heart`) | 26.825s WAV -> 720x1280 solid-color MP4 |
| ASR model | `base` (`cpu`, `int8`, `RLIMIT_DATA=3072 MB`) | `whisper` inside standalone batch child |
| Gate result | `passed` | `language=en`, `prob=0.9991` |
| Word Error Rate (WER) | `0.087` | Clean synthetic speech baseline (`< 0.15` target) |
| Transcription time / RTF | `3.27s` / `0.1219` | Over `26.825s` audio |
| Full batch wall time | `6.402s` | Cut + ASS wrap/fit + burn + frame diff check |
| Standalone peak RSS | `980.1 MB` | `resource.getrusage(RUSAGE_SELF).ru_maxrss` |
| Frame diff check passed | `True` | `safe_ink=19923px`, `top=0px`, `bottom=0px` |
| Caption horizontal margins | `L=114px`, `R=114px` | `min_x=114`, `max_x=605` (`>= 40px` target) |

## Caveat

This artifact validates deterministic end-to-end execution on clean synthetic TTS speech (easiest acoustic input). Real camera/mic clips must still be validated separately via `./jarvis-clips-batch`.

## Transcript Comparison

- **Reference**: Today we are testing the automated short form video clipping pipeline from start to finish. Every incoming recording is transcribed locally with precise word level timing so no spoken phrase gets sliced mid word. Sentences are grouped into clean twenty to forty five second highlights before centered captions are rendered inside the safe viewing area. Finally, each finished clip is exported directly to drafts and logged for daily review.
- **Hypothesis**: Today, we are testing the automated short-form video clipping pipeline from start to finish. Every incoming recording is transcribed locally with precise word-level timing, so no spoken phrase gets sliced mid-word. Sentences are grouped into clean 20-45 second highlights, but for centered captions are rendered inside the safe viewing area. Finally, each finished clip is exported directly to drafts and logged for daily review.

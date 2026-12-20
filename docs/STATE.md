# Jarvis Machine & Project State

> Verified from the machine 2026-12-20: HEAD `15c5dc9 progress: SUPERSEDING CORRECTION — 4 lines in e036cb7 were placeholder or wrong; actual verdict: proof ladder is seeded data (clip_20261220T154727Z_b7d398 paid, payout=0.0, template URL), not real income` on `main`. Full suite: 200 passed, 24 subtests passed.
> For full change history since 2026-12-16, see PROGRESS.md Session Log (PROGRESS.md = append-only audit log; this file = current state summary).


Updated: 2026-12-20 | Branch: `main` | Repo: `/home/ahmedyidris/jarvis`

## 1. Environment & Resource State (Task B & Current Host Check)

- **Python interpreter selection & `requirements.txt`**: `./jarvis-clips-batch` explicitly selects `/home/ahmedyidris/venv-ai/bin/python3` (`Python 3.11.16`) before falling back to `command -v python3` (`Python 3.13.5` in `/usr/bin/python3` lacks `faster-whisper`, `ctranslate2`, and TTS packages). Exact pipeline dependencies (`faster-whisper==1.2.1`, `ctranslate2==4.8.1`, `onnxruntime==1.28.0`, `kokoro-onnx==0.3.9`, `soundfile==0.14.0`, `numpy==2.4.6`, `piper-tts==1.6.0`, `pytest==9.1.1`) are pinned in `/home/ahmedyidris/jarvis/requirements.txt`.

- **Orphaned `jarvis-x` stack stopped (Task B)**: Verified `/proc/26818`, `/proc/26820` (`uvicorn`), and `/proc/26821` (`tts_worker.py`) had zero dependencies from `/home/ahmedyidris/jarvis`, stopped PID `26818` (`SIGTERM`), and confirmed exit.
- **Host memory relief (Task B `free -m`)**: `3793 MB` available -> `4051 MB` available (+`258 MB`), swap `0`.
- **Latest host disk & RAM (`./jarvis-status`)**: `39.04 GB` free (`43.9%` used on `/home/ahmedyidris/jarvis`), `1113 MB` free / `3805 MB` available (of `14458 MB`), `STOP` file clear.
- **Daemon (`jarvisd`) note**: `./jarvis-daemon start` executes `jarvis.runner` (`Started jarvisd (PID 36841)` and printed Morning Report cleanly; note tool subreaper tears down background children on command exit, so start `./jarvis-daemon start` from a persistent interactive terminal when keeping `jarvisd` running across sessions).

## 2. Weighted Phase Status Table (`./jarvis-status` = `83% weighted`)

| Phase | Status | Earned | Weight |
|---|---|---:|---:|
| Phase 0-1: Audit & Config Scaffold | done | 5% | 5% |
| Phase 2: Groq Brain & Offline Fallback | done | 8% | 10% |
| Phase 3-4: 720x1280 Clipper & Inbox Watcher | done | 10% | 10% |
| Phase 5 & D-E: Scheduler, Digest, Daily Prep & Health | done | 10% | 10% |
| Phase 6: Approval Gate (Post-Approval Executors Pending) | partial | 5% | 10% |
| Phase 7: Paper-Only Trader | done | 5% | 5% |
| Phase A-B & Skills: Core Executor, Wiki+FTS5 & 17 Skills | done | 12% | 15% |
| Phase C: Voice (Kokoro/Piper/--loop/--voice/Router/Lazy EGTTS) | partial | 7% | 10% |
| Autonomy Layer (Queue, Runner, Daemon, Morning Report) | done | 13% | 15% |
| Money Tracker (SQLite Campaigns, Clips & Daily Alerts) | done | 4% | 4% |
| Clip Batching, Captions & Campaign Outreach | partial | 4% | 6% |
| **Total Weighted Completion** | — | **83%** | **100%** |

## 3. Clip Pipeline Commits & Test Coverage (`50` pytest tests)

- **C1 (`88d3680`)** — Confidence gate `CAPTION_MIN_LANGUAGE_PROB = 0.75` (`jarvis/clipper.py`, `config.json`, `jarvis/watch_clips.py`):
  - `tests/test_jarvis.py`: `test_phase3_clipper_low_language_probability_skips_and_continues_batch`, `test_phase4_watcher_ignores_non_mp4_survives_bad_file_and_dedups`.
- **C2 (`f7a3c9a`)** — Isolated batch clip runner & manifest (`jarvis/clip_batch.py`, `jarvis-clips-batch`, `jarvis/clipper.py --batch`, `jarvis/config.py`, `config.json` `clips_done`):
  - `tests/test_jarvis_clip_batch.py`: `test_deterministic_clip_name_format_and_stability`, `test_jarvis_clips_batch_wrapper_syntax_and_exec`, `test_batch_three_clips_middle_corrupt_moves_only_valid_to_done`, `test_clipper_cli_batch_flag_delegates_to_clip_batch`.
- **C3 (`aee6e4d`)** — Word-timestamp sentence-boundary DP segmenter (`SEGMENT_MIN_S = 20.0`, `SEGMENT_MAX_S = 45.0`, `SEGMENT_HARD_DISCARD_S = 15.0` in `jarvis/clipper.py` & `config.json`):
  - `tests/test_jarvis_clip_batch.py`: `test_select_sentence_segments_lookahead_avoids_short_orphan_and_respects_bounds`, `test_select_sentence_segments_discards_short_clips_and_short_trailing_orphan`, `test_run_clip_batch_wires_sentence_segmenter_by_default`.
- **C4 (`1166322`)** — Safe-zone ASS subtitles (`720x1280`, bold `DejaVu Sans`, `y` strictly in `(128, 1024)`), `ffmpeg` burn-in, and PNG verification (`jarvis/captions.py`):
  - `tests/test_jarvis_clip_batch.py`: `test_build_ass_subtitles_event_count_and_safe_band`, `test_burn_captions_ass_and_extract_verification_frame_pixels`.
- **C5 (`e198954`)** — WER helper & synthetic speech E2E assets (`jarvis/captions.py`, `data/test_assets/synthetic_speech_30s.txt`, `.gitignore`):
  - `tests/test_jarvis_clip_batch.py`: `test_compute_word_error_rate_normalization_and_distance`.
- **C6 (`d1cdbdf`)** — Nullable `campaign_id` clip ledger & batch wiring (`jarvis/money.py`, `jarvis/clip_batch.py`):
  - `tests/test_jarvis_money.py`: `test_standalone_finished_clip_allows_null_campaign_and_migrates_legacy_db`, `test_money_schema_campaign_clip_submit_and_empty_daily_line`, `test_daily_money_line_in_report_status_and_jarvis_money_cli`.
- **Task D (HEAD commit)** — Updated `jarvis/project_status.py` (`Clip Batching, Captions & Campaign Outreach` = `4%/6%`, total `83%`), updated `tests/test_jarvis_autonomy.py` (`test_jarvis_status_output_and_cli_script`), and rewrote `docs/STATE.md`.

## 4. Measured End-to-End Pipeline Benchmark (C5 Synthetic Speech Proof)

- **Input fixture**: `data/test_assets/synthetic_speech_30s.txt` (70 words) -> Kokoro (`af_heart`) WAV `26.825s` -> muxed `720x1280` solid-navy MP4.
- **Outputs**: `/home/ahmedyidris/jarvis-clips/drafts/synthetic_speech_30s_1_2d33a28c.mp4` (`0.00s..26.18s`) and `/home/ahmedyidris/jarvis-clips/drafts/synthetic_speech_30s_1_2d33a28c.verify.png`.
- **ASR (`base`, `cpu`, `int8`, `RLIMIT_DATA = 3072 MB`)**:
  - Detected language: `en` | Probability: `0.9991` (threshold `0.75`, gate `passed`)
  - Word Error Rate (WER): `0.087` (`8.7%` vs `15%` max target)
  - Batch runtime (standalone Whisper + ffmpeg): transcribe `2.647s`, `RTF = 0.0987`, `peak_rss_mb = 568.6 MB` (`current_rss_mb = 382.95 MB`)
  - Combined Kokoro TTS + Whisper process run: transcribe `4.22s`, `RTF = 0.1573`, `peak_rss_mb = 1459.0 MB`
- **Visual & Safe-Zone Check**: PNG inspected (`720x1280`, centered bold white `"Sentences are grouped into"`, `safe_band_bright_px = 8592`, `top_unsafe_bright_px = 0`, `bottom_unsafe_bright_px = 0`).

## 5. Open Priorities & `OPEN.md` Status

- **`docs/OPEN.md`**: Not created (zero blocking ambiguities encountered during Task B–D).
- **Next Priorities**:
  1. Drop a 20–30s real talking MP4 clip in `~/jarvis-clips/inbox` and run `./jarvis-clips-batch` to validate real camera/microphone speech, Whisper `base` confidence/WER, and visual caption framing.
  2. Build campaign discovery/matching + post-approval upload executors (`Phase 6` remaining `5%`, `Clip Batching & Outreach` remaining `2%`) only after manual Whop payout/geo validation.
  3. Complete `Phase C` remaining voice items (`--voice` live mic loop verification and Arabic `egtts` mount alignment `/mnt/shared/MyFiles/egtts-v0.1`).

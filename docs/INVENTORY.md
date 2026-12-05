# Chromebook Disk, Old Projects & Dependency Inventory

**Scanned:** 2026-12-05 15:01 EET (`du -sh` + `du -sb` + `stat` on `/home/ahmedyidris`, plus import & config cross-check of `~/jarvis`).
**Disk baseline:** `72 GB` total on `/home/ahmedyidris`, `48 GB` used, `24 GB` free (`df -h ~`, Dec 5 14:52) after cleanup of `~/starnet` and `~/hermes-agent`.
**Rule:** Read-only audit; nothing outside `~/jarvis` was modified and nothing was deleted.

---

## 1. Every Directory Over 100 MB Under `/home/ahmedyidris` + Old Project / Backup / Reference Directories (Sorted Biggest First)

> Sorted strictly descending by `du -sb` size. Indented sub-rows break down notable >100 MB caches or extracted old-project folders already counted inside their parent directory so you can clean selectively without guessing.

| # | Path | Size (`du -sh` / exact bytes) | Last Modified | Anything in `~/jarvis` Uses / Imports It? | Verdict | Notes |
|---|---|---|---|---|---|---|
| 1 | `/home/ahmedyidris/.ollama` | **15 GB** (`15,238,734,404`) | 2026-09-23 | **No** (`~/jarvis` uses Groq API + offline rules) | **safe to delete** | Biggest single disk consumer (local LLM weights, unused on this 14 GB 0-swap box). |
| 2 | `/home/ahmedyidris/.cache` | **3.9 GB** (`4,097,472,621`) | 2026-12-05 | **Runtime model weights only** (Whisper `tiny`/`base`/`small`) | **keep** (prune subdirs) | Keep active STT cache; prune unused caches below (~3.1 GB reclaimable). |
| — | `~/.cache/huggingface` *(inside `.cache`)* | 3.7 GB (`3,881,305,358`) | 2026-09-08 | **Runtime load** by `faster_whisper` (`clipper.py`, `voice.py`) | **keep** (delete `large-v3`) | `faster-whisper-large-v3` (`2.9G`) is unused; keep `small` (`464M`), `base` (`142M`), `tiny` (`75M`). |
| — | `~/.cache/cloud-code` *(inside `.cache`)* | 100 MB (`104,655,228`) | 2026-09-24 | **No** | **safe to delete** | Legacy IDE cache. |
| — | `~/.cache/node-gyp` / `~/.cache/starnet` *(inside `.cache`)* | 52 MB + 42 MB | 2026-09-09 / 09-24 | **No** (`starnet` was removed) | **safe to delete** | Orphaned build/tool caches. |
| 3 | `/home/ahmedyidris/venv-ai` | **3.7 GB** (`3,782,198,646`) | 2026-09-21 | **Yes — active Python 3.11.16 runtime & imports** | **keep** | Invoked by `start.sh`, `talk.sh`, `status.sh`, `jarvis-*`; supplies `faster_whisper`, `kokoro_onnx`, `soundfile`, `piper`, `pytest`, and lazy `torch`. |
| 4 | `/home/ahmedyidris/.claude` | **1.9 GB** (`1,939,503,012`) | 2026-09-25 | **No** (skills were copied into `~/jarvis/skills`) | **archive** | Claude Code cache/plugins/session backups; safe to delete if unused. |
| 5 | `/home/ahmedyidris/.local` | **1.8 GB** (`1,825,457,553`) | 2026-09-08 *(children Dec 5)* | **Yes — AGY CLI + Piper voice packs + Python 3.11** | **keep** (prune `.old` & `pipx`) | Breakdown below. |
| — | `~/.local/bin` *(inside `.local`)* | 660 MB (`691,182,633`) | 2026-12-05 | **Yes** (`agy`, `uv`, `python3.11` symlink) | **keep** (delete `agy.*.old`) | `agy.1796473886548808959.old` (`275M`) is an old AGY binary copy (`safe to delete`). |
| — | `~/.local/share/pipx` *(inside `.local`)* | 669 MB (`658,460,549`) | 2026-09-23 | **No** (holds `aider-chat` venv) | **archive** | Keep only if using `aider`; safe to delete otherwise. |
| — | `~/.local/share/piper-tts` *(inside `.local`)* | 242 MB (`252,824,994`) | 2026-09-08 | **Yes — runtime TTS voices** (`voice.py`) | **keep** | Contains `en_US-amy-medium` & Arabic `ar_JO-kareem-medium` Piper fallback packs. |
| — | `~/.local/share/uv` *(inside `.local`)* | 236 MB (`217,687,639`) | 2026-09-08 | **Yes — target of `venv-ai` Python 3.11.16** | **keep** | Deleting this breaks `/home/ahmedyidris/venv-ai/bin/python3` symlink! |
| 6 | `/home/ahmedyidris/.rustup` | **1.5 GB** (`1,356,875,492`) | 2026-09-23 | **No** | **safe to delete** | Rust toolchains used only for old `mystic-oasis-core`. |
| 7 | `/home/ahmedyidris/.bun` | **1.2 GB** (`1,233,030,935`) | 2026-09-08 | **No** | **safe to delete** | JS runtime cache; `~/jarvis` does not use Bun. |
| 8 | `/home/ahmedyidris/.vscode` | **901 MB** (`888,174,468`) | 2026-09-23 | **No** | **safe to delete** | Unused IDE extensions/cache if editing in terminal/AGY. |
| 9 | `/home/ahmedyidris/jarvis-x` | **836 MB** (`797,391,028`) | 2026-09-24 | **No Python imports, YES runtime Kokoro models** | **archive** | `jarvis/voice.py` & `config.json` load `~/jarvis-x/models/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}` (~354 MB). Move/copy those 2 files into `~/jarvis` before archiving/deleting the rest of `jarvis-x`. |
| 10 | `/home/ahmedyidris/.npm-global` | **586 MB** (`558,459,187`) | 2026-09-08 | **No** | **safe to delete** | Global npm packages; `~/jarvis` is Node-free. |
| 11 | `/home/ahmedyidris/.composio` | **340 MB** (`356,298,624`) | 2026-09-09 | **No** | **safe to delete** | Legacy Composio CLI install. |
| 12 | `/home/ahmedyidris/.cargo` | **283 MB** (`253,069,910`) | 2026-09-24 | **No** | **safe to delete** | Cargo registry cache for `mystic-oasis-core` / `llmfit`. |
| 13 | `/home/ahmedyidris/.opencode` | **260 MB** (`272,410,847`) | 2026-12-05 | **No** | **archive** | Recently modified AI CLI cache; remove only if unused. |
| 14 | `/home/ahmedyidris/llmfit` | **60 MB** (`60,709,559`) | 2026-09-20 | **No** | **safe to delete** | Rust hardware-fit helper source repo (binary already in `~/.local/bin/llmfit`). |
| 15 | `/home/ahmedyidris/jarvis` | **53 MB** (`52,785,687`) | 2026-12-05 | **Active Jarvis repo** | **keep** | Production codebase (`~8.8k` Python/test lines, copied `skills/` = 35M). |
| 16 | `/home/ahmedyidris/jarvis-clips` | **22 MB** (`22,138,554`) | 2026-12-03 | **Yes — runtime media staging (`config.json`)** | **keep** | `inbox/` and `drafts/` used by `clipper.py` and `watch_clips.py`. |
| 17 | `/home/ahmedyidris/reference` | **22 MB** (`19,469,863`) | 2026-12-03 | **No** | **archive** | Read-only extracted legacy zips (see sub-entries below). |
| — | `~/reference/my-second-brain` *(inside `reference`)* | 9.5 MB (`9,189,206`) | 2026-12-03 | **No** | **archive** | Reference extract duplicate of `~/my-second-brain`. |
| — | `~/reference/mystic-oasis` *(inside `reference`)* | 7.0 MB (`5,969,412`) | 2026-12-03 | **No** | **archive** | Earlier snapshot of `jarvis-x` JS workspace. |
| — | `~/reference/mystic-oasis-core` *(inside `reference`)* | 3.5 MB (`2,650,200`) | 2026-12-03 | **No** | **archive** | Rust core patterns already ported to `jarvis/safety.py` & `jarvis/health.py`. |
| — | `~/reference/gta6-pipeline` *(inside `reference`)* | 1.7 MB (`1,661,045`) | 2026-12-03 | **No** | **archive** | Old GTA 6 clip pipeline reference (0 rendered outputs; unported). |
| 18 | `/home/ahmedyidris/my-second-brain` | **9.8 MB** (`9,448,620`) | 2026-09-11 | **No** (pattern ported to `~/jarvis/data/memory`) | **archive** | Contains older personal wiki notes & `graphify-out/` not yet merged into `~/jarvis/data/memory`. |
| 19 | `/home/ahmedyidris/jarvis-backup-1205` | **5.9 MB** (`5,476,339`) | 2026-12-05 | **No** | **archive** | Dec 5 pre-aider checkpoint backup of `~/jarvis`; delete only after git push to private backup remote. |
| 20 | `/home/ahmedyidris/.hermes` | **4.5 MB** (`3,844,601`) | 2026-12-05 | **No** | **archive** | Runtime `SOUL.md` & SQLite state from removed `~/hermes-agent`. |
| 21 | `/home/ahmedyidris/.jarvis-x` | **216 KB** (`214,437`) | 2026-09-23 | **No** | **archive** | Legacy `jarvis-x` `.env` & `ollama-serve.log`; check before removing. |
| 22 | `~/jarvis-x-backup-20260908_084841.tar.gz.sha256` | **4 KB** (`65`) | 2026-09-08 | **No** | **safe to delete** | Orphaned checksum file (archive tarball already removed). |

*(External ChromeOS shared folder note: `/mnt/shared/MyFiles/egtts-v0.1` (~5.6 GB) and `voicetut-tts` (~2.4 GB) sit on ChromeOS shared storage outside `/home/ahmedyidris`; `jarvis/engines/egtts.py` defaults to `/mnt/chromeos/MyFiles/egtts-v0.1` and loads lazily only when Coqui `TTS` and matching paths exist, so neither is loaded right now.)*

---

## 2. Quick Reclaim Summary (When Needed — Nothing Deleted Yet)

- **Zero-risk deletions (~21+ GB recoverable without breaking anything in `~/jarvis`):**
  1. `~/.ollama` (`15 GB`, if keeping brain in cloud)
  2. `~/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3` (`2.9 GB`)
  3. `~/.rustup` (`1.5 GB`) + `~/.cargo` (`283 MB`)
  4. `~/.bun` (`1.2 GB`) + `~/.npm-global` (`586 MB`) + `~/.composio` (`340 MB`) + `~/.vscode` (`901 MB`)
  5. `~/.local/bin/agy.1796473886548808959.old` (`275 MB`)
- **Do NOT delete without care:**
  - `~/venv-ai` (`3.7 GB`) & `~/.local/share/uv` (`236 MB`) — active Python interpreter and symlinks.
  - `~/jarvis-x/models/kokoro/` (~354 MB inside `~/jarvis-x`) — active Kokoro TTS model/voices.
  - `~/.local/share/piper-tts` (`242 MB`) — active Piper EN/AR fallback voices.
  - `~/.cache/huggingface/hub/models--Systran--faster-whisper-{base,small,tiny*}` — active STT cache.
  - `~/.config/jarvis/.env` — Groq API key (outside `~/jarvis` git).

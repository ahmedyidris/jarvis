"""Voice-first STT/TTS + Push-to-Talk CLI for Jarvis.

Reuses the verified Chromebook fixes from ~/jarvis-x/code/{kokoro.js,tts_engine.py,stt_engine.py}:
- Local STT via faster-whisper ('tiny' default, 'base' fallback, int8 CPU, local_files_only first).
- Local TTS prefers Kokoro ONNX (kokoro-onnx + soundfile, cached lazily) using
  ~/jarvis-x/models/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}, falling back cleanly to
  piper-tts ('en_US-amy-medium', skipping Debian's /usr/bin/piper GTK app), then plain text.
- Clean text-first fallback (--text, --chat, --loop) and WAV mode (--audio) when mic/audio
  playback is unavailable inside restricted containers.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from typing import Any, Callable

from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.core import JarvisCore
from jarvis.memory import MemoryStore
from jarvis.safety import (
    KillSwitchActiveError,
    LowMemoryError,
    append_action,
    assert_not_stopped,
    redact_text,
    require_ram_headroom,
)

DEFAULT_KOKORO_MODEL = "~/jarvis-x/models/kokoro/kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = "~/jarvis-x/models/kokoro/voices-v1.0.bin"
_KOKORO_CACHE: dict[tuple[str, str, int], Any] = {}

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_ACTION_HINTS = (
    "check health",
    "system health",
    "run paper",
    "list clips",
    "list approvals",
    "generate digest",
    "remember ",
    "draft ",
)


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def resolve_piper_binary() -> str | None:
    """Locate the real piper-tts binary without picking Debian's /usr/bin/piper GTK app."""
    candidates = [
        Path(sys.executable).parent / "piper",
        Path.home() / "venv-ai" / "bin" / "piper",
        Path.home() / ".local" / "bin" / "piper",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    found = shutil.which("piper")
    if found and Path(found).resolve() != Path("/usr/bin/piper"):
        return found
    return None


def resolve_piper_voice(
    text: str,
    cfg: dict[str, Any],
    *,
    voice_override: str | None = None,
    language: str | None = None,
) -> tuple[Path, Path] | None:
    """Return (onnx_path, config_json_path) if an installed Piper voice pack exists."""
    voice_cfg = cfg.get("voice", {})
    voices_dir = Path(os.path.expanduser(str(voice_cfg.get("piper_voices_dir", "~/.local/share/piper-tts/voices"))))
    if not voices_dir.is_dir():
        return None

    is_ar = language == "ar" or (language is None and contains_arabic(text))
    chosen = voice_override or (
        voice_cfg.get("piper_arabic_voice", "ar_JO-kareem-medium")
        if is_ar
        else voice_cfg.get("piper_voice", "en_US-amy-medium")
    )
    onnx = voices_dir / f"{chosen}.onnx"
    cfg_json = voices_dir / f"{chosen}.onnx.json"
    if onnx.is_file() and cfg_json.is_file():
        return onnx, cfg_json

    # Fallback to any available .onnx voice pack if configured name isn't downloaded
    for candidate in sorted(voices_dir.glob("*.onnx")):
        pair = candidate.with_suffix(".onnx.json")
        if pair.is_file():
            return candidate, pair
    return None


def resolve_kokoro_paths(cfg: dict[str, Any] | None = None) -> tuple[Path, Path] | None:
    """Return (model_path, voices_path) if Kokoro ONNX model and voices files exist."""
    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    model_path = Path(os.path.expanduser(str(voice_cfg.get("kokoro_model", DEFAULT_KOKORO_MODEL))))
    voices_path = Path(os.path.expanduser(str(voice_cfg.get("kokoro_voices", DEFAULT_KOKORO_VOICES))))
    if model_path.is_file() and voices_path.is_file():
        return model_path, voices_path
    return None


def _get_kokoro_engine(kokoro_cls: Any, model_path: Path, voices_path: Path) -> Any:
    """Lazily instantiate and cache Kokoro ONNX by file paths and class identity."""
    key = (str(model_path), str(voices_path), id(kokoro_cls))
    instance = _KOKORO_CACHE.get(key)
    if instance is None:
        instance = kokoro_cls(str(model_path), str(voices_path))
        _KOKORO_CACHE[key] = instance
    return instance


def probe_voice_capabilities(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Report non-destructively what mic, STT, TTS, and playback capabilities exist."""
    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    kokoro_paths = resolve_kokoro_paths(config)
    piper_bin = resolve_piper_binary()
    piper_voice = resolve_piper_voice("hello", config)
    recorder = next((b for b in ("arecord", "pw-record", "parec") if shutil.which(b)), None)
    player = next((b for b in ("aplay", "pw-play", "paplay", "ffplay") if shutil.which(b)), None)
    try:
        import faster_whisper  # noqa: F401

        stt_available = True
    except ImportError:
        stt_available = False

    try:
        import kokoro_onnx  # noqa: F401
        import soundfile  # noqa: F401

        kokoro_pkg = True
    except ImportError:
        kokoro_pkg = False

    return {
        "stt_package_installed": stt_available,
        "stt_model": voice_cfg.get("stt_model", "tiny"),
        "preferred_tts": voice_cfg.get("tts_engine", "kokoro"),
        "kokoro_packages_installed": kokoro_pkg,
        "kokoro_model_ready": str(kokoro_paths[0]) if kokoro_paths else None,
        "piper_binary": piper_bin,
        "piper_voice_ready": str(piper_voice[0]) if piper_voice else None,
        "recorder_binary": recorder,
        "player_binary": player,
        "snd_devices_present": Path("/dev/snd").is_dir(),
    }


def transcribe_audio(
    audio_source: Path | bytes,
    cfg: dict[str, Any] | None = None,
    *,
    language: str | None = None,
    ram_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Transcribe speech locally with faster-whisper ('tiny' default, 'base' fallback)."""
    config = cfg or load_config()
    assert_not_stopped(config, "voice transcription")
    require_ram_headroom(config, job_name="voice_stt", meminfo_override=ram_override)
    logger = setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return {
            "ok": False,
            "text": "",
            "model": None,
            "language": None,
            "error": "faster-whisper is not installed in this Python interpreter (use ~/venv-ai/bin/python3).",
        }

    voice_cfg = config.get("voice", {})
    primary = str(voice_cfg.get("stt_model", "tiny"))
    fallback = str(voice_cfg.get("stt_fallback_model", "base"))
    compute_type = str(voice_cfg.get("stt_compute_type", "int8"))
    device = str(voice_cfg.get("stt_device", "cpu"))

    models = [primary]
    if fallback and fallback != primary:
        models.append(fallback)

    model = None
    used_model = None
    last_err = ""
    for size in models:
        try:
            try:
                model = WhisperModel(size, device=device, compute_type=compute_type, local_files_only=True)
            except Exception:
                model = WhisperModel(size, device=device, compute_type=compute_type)
            used_model = size
            break
        except Exception as exc:
            last_err = str(exc)
            logger.warning("Failed loading faster-whisper '%s': %s", size, exc)

    if model is None:
        return {"ok": False, "text": "", "model": None, "language": None, "error": last_err or "model unavailable"}

    source_arg: Any = io.BytesIO(audio_source) if isinstance(audio_source, (bytes, bytearray)) else str(audio_source)
    segments, info = model.transcribe(source_arg, beam_size=1, vad_filter=True, language=language)
    text = " ".join((seg.text or "").strip() for seg in segments).strip()
    return {
        "ok": True,
        "text": text,
        "model": used_model,
        "language": getattr(info, "language", language),
    }


def synthesize_with_kokoro(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    voice_override: str | None = None,
    lang_override: str | None = None,
) -> dict[str, Any]:
    """Synthesize spoken audio using kokoro-onnx and soundfile."""
    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    paths = resolve_kokoro_paths(config)
    if not paths:
        return {"ok": False, "engine": "kokoro", "wav_path": None, "reason": "Kokoro model/voices files missing"}

    try:
        from kokoro_onnx import Kokoro
        import soundfile as sf
    except ImportError as exc:
        return {"ok": False, "engine": "kokoro", "wav_path": None, "reason": f"Kokoro dependencies missing: {exc}"}

    model_path, voices_path = paths
    k_voice = str(voice_override or voice_cfg.get("kokoro_voice", "af_heart"))
    k_lang = str(lang_override or voice_cfg.get("kokoro_lang", "en-us"))
    k_speed = float(voice_cfg.get("kokoro_speed", 1.0))

    try:
        kokoro = _get_kokoro_engine(Kokoro, model_path, voices_path)
        create_kwargs: dict[str, Any] = {"voice": k_voice, "lang": k_lang}
        try:
            sig = inspect.signature(kokoro.create)
            if "speed" in sig.parameters:
                create_kwargs["speed"] = k_speed
            # Avoid librosa.effects.trim when pandas/numpy ABI conflicts in venv-ai.
            if "trim" in sig.parameters:
                create_kwargs["trim"] = False
        except (TypeError, ValueError):
            pass

        samples, sample_rate = kokoro.create(text, **create_kwargs)
        sf.write(str(out_wav_path), samples, int(sample_rate))
        if out_wav_path.is_file() and out_wav_path.stat().st_size > 44:
            return {"ok": True, "engine": "kokoro", "voice": k_voice, "wav_path": str(out_wav_path)}
        return {"ok": False, "engine": "kokoro", "wav_path": None, "reason": "Kokoro produced empty WAV"}
    except Exception as exc:
        return {"ok": False, "engine": "kokoro", "wav_path": None, "reason": str(exc)}


def synthesize_with_piper(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any],
    *,
    voice_override: str | None = None,
    language: str | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Synthesize spoken audio via local Piper ONNX CLI using explicit --model/--config paths."""
    piper_bin = resolve_piper_binary()
    voice_pair = resolve_piper_voice(text, cfg, voice_override=voice_override, language=language)
    if not piper_bin or not voice_pair:
        return {"ok": False, "engine": "piper", "wav_path": None, "reason": "Piper binary or voice pack unavailable"}

    onnx_path, cfg_path = voice_pair
    cmd = [
        piper_bin,
        "--model",
        str(onnx_path),
        "--config",
        str(cfg_path),
        "--output-file",
        str(out_wav_path),
    ]
    try:
        proc = subprocess_run(cmd, input=text.encode("utf-8"), capture_output=True, check=False, timeout=45)
        if proc.returncode == 0 and out_wav_path.is_file() and out_wav_path.stat().st_size > 44:
            return {"ok": True, "engine": "piper", "voice": onnx_path.stem, "wav_path": str(out_wav_path)}
        return {"ok": False, "engine": "piper", "wav_path": None, "reason": "Piper exited without valid WAV"}
    except (subprocess.SubprocessError, OSError) as exc:
        return {"ok": False, "engine": "piper", "wav_path": None, "reason": str(exc)}


def synthesize_speech(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    voice_override: str | None = None,
    language: str | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Synthesize speech: prefer Kokoro ONNX, fall back to Piper amy, then plain text."""
    config = cfg or load_config()
    assert_not_stopped(config, "voice synthesis")
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    clean_text = redact_text(text).strip()
    if not clean_text:
        return {"ok": False, "engine": "none", "wav_path": None, "reason": "empty text"}

    voice_cfg = config.get("voice", {})
    is_ar = language == "ar" or (language is None and contains_arabic(clean_text))
    kokoro_reason = ""
    if (not is_ar) and voice_cfg.get("tts_engine", "kokoro") != "piper":
        kokoro_res = synthesize_with_kokoro(
            clean_text,
            out_wav_path,
            config,
            voice_override=voice_override if voice_override and "_" in voice_override and not voice_override.startswith("en_") else None,
        )
        if kokoro_res.get("ok"):
            return kokoro_res
        kokoro_reason = str(kokoro_res.get("reason", "Kokoro failed"))

    piper_res = synthesize_with_piper(
        clean_text,
        out_wav_path,
        config,
        voice_override=voice_override,
        language=language,
        subprocess_run=subprocess_run,
    )
    if piper_res.get("ok"):
        return piper_res

    logger = setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log")
    logger.warning(
        "TTS unavailable (kokoro=%s, piper=%s); falling back to plain text.",
        kokoro_reason or "skipped",
        piper_res.get("reason", "unavailable"),
    )
    return {
        "ok": False,
        "engine": "text_only",
        "wav_path": None,
        "reason": "Kokoro and Piper unavailable; falling back to plain text.",
    }


def play_audio_file(wav_path: Path) -> dict[str, Any]:
    """Attempt local audio playback via aplay/pw-play/paplay/ffplay without failing headless."""
    if not wav_path.is_file():
        return {"played": False, "reason": "wav file missing"}
    candidates = [
        ("aplay", ["-q", str(wav_path)]),
        ("pw-play", [str(wav_path)]),
        ("paplay", [str(wav_path)]),
        ("ffplay", ["-autoexit", "-nodisp", "-loglevel", "quiet", str(wav_path)]),
    ]
    for binary, argv in candidates:
        exe = shutil.which(binary)
        if not exe:
            continue
        try:
            proc = subprocess.run([exe, *argv], capture_output=True, check=False, timeout=30)
            if proc.returncode == 0:
                return {"played": True, "player": binary}
        except (subprocess.SubprocessError, OSError):
            continue
    return {"played": False, "reason": "no working audio playback device in container"}


def record_push_to_talk(
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    seconds: int | None = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Record push-to-talk audio from microphone via arecord/pw-record."""
    config = cfg or load_config()
    assert_not_stopped(config, "microphone recording")
    voice_cfg = config.get("voice", {})
    sample_rate = int(voice_cfg.get("sample_rate", 16000))
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    arecord = shutil.which("arecord")
    if not arecord:
        return {"ok": False, "error": "arecord not found; install alsa-utils or use --text/--chat mode."}

    if seconds is not None and seconds > 0:
        cmd = [arecord, "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1", "-d", str(int(seconds)), str(out_wav_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=seconds + 10)
            if proc.returncode == 0 and out_wav_path.is_file() and out_wav_path.stat().st_size > 1000:
                return {"ok": True, "wav_path": str(out_wav_path)}
            return {"ok": False, "error": proc.stderr.strip() or "arecord failed"}
        except (subprocess.SubprocessError, OSError) as exc:
            return {"ok": False, "error": str(exc)}

    # Interactive push-to-talk: press Enter to stop recording cleanly.
    input_fn("Press [Enter] and speak (press [Enter] again to stop)...")
    cmd = [arecord, "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1", str(out_wav_path)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        return {"ok": False, "error": f"Unable to open microphone: {exc}"}

    try:
        input_fn("Recording... Press [Enter] to send to Jarvis.")
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    if out_wav_path.is_file() and out_wav_path.stat().st_size > 1000:
        return {"ok": True, "wav_path": str(out_wav_path)}
    stderr = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
    return {"ok": False, "error": stderr or "Recorded clip was empty or mic is muted in ChromeOS."}


def _offline_voice_answer(query: str, memory_context: str, core_summary: str = "") -> str:
    parts: list[str] = []
    if core_summary:
        parts.append(core_summary)
    elif memory_context:
        first_line = memory_context.splitlines()[0].lstrip("- ").strip()
        parts.append(f"From my memory: {first_line}")
    else:
        parts.append(
            f"I am currently in offline mode without a Groq key, so I cannot reason dynamically on '{query[:60]}'."
        )
    parts.append("Add your Groq key to ~/.config/jarvis/.env when ready for full answers.")
    return " ".join(parts)


def answer_query(
    query: str,
    cfg: dict[str, Any] | None = None,
    *,
    speak: bool = True,
    play: bool = False,
    language: str | None = None,
    brain: GroqBrain | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run one voice-first query: STOP check -> Memory recall -> Core/Groq -> Optional TTS."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    assert_not_stopped(config, "voice turn")

    clean_query = redact_text(query).strip()
    if not clean_query:
        return {"ok": False, "query": "", "reply": "Please ask a non-empty question.", "tts": {"ok": False}}

    memory = MemoryStore(config)
    memory_context = memory.recall_as_context(clean_query, limit=3, max_chars=1200)

    q_lower = clean_query.lower()
    core_summary = ""
    if any(hint in q_lower for hint in _ACTION_HINTS):
        core = JarvisCore(config, brain=brain)
        core_out = core.run_goal(clean_query, enqueue=False)
        core_summary = f"Completed task ({core_out['status']}) using {len(core_out['results'])} step(s)."

    client = brain or GroqBrain(config)
    is_ar = language == "ar" or (language is None and contains_arabic(clean_query))
    lang_rule = (
        "Reply in natural Egyptian Arabic, crisp spoken sentences without markdown."
        if is_ar
        else "Reply in 1 to 3 clear spoken sentences, no markdown bullets or code blocks."
    )
    sys_prompt = (
        "You are Jarvis, an autonomous personal assistant helping the user earn money and manage their Chromebook. "
        + lang_rule
    )
    user_prompt = clean_query
    if memory_context:
        user_prompt += f"\n\nMemory context:\n{memory_context}"
    if core_summary:
        user_prompt += f"\n\nAction result:\n{core_summary}"

    brain_res = client.chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}])
    if brain_res.ok and brain_res.content:
        reply_text = brain_res.content
        source = f"groq:{brain_res.model}"
    else:
        reply_text = _offline_voice_answer(clean_query, memory_context, core_summary=core_summary)
        source = "offline_memory_fallback"

    tts_res: dict[str, Any] = {"ok": False, "engine": "skipped", "wav_path": None}
    play_res: dict[str, Any] = {"played": False}
    if speak:
        audio_dir = get_path(config, "data_dir") / "audio"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_wav = audio_dir / f"reply_{stamp}.wav"
        tts_res = synthesize_speech(
            reply_text,
            out_wav,
            config,
            language="ar" if is_ar else "en",
            subprocess_run=subprocess_run,
        )
        if play and tts_res.get("ok") and tts_res.get("wav_path"):
            play_res = play_audio_file(Path(tts_res["wav_path"]))

    append_action(
        action="voice_turn",
        risk_level="safe_local",
        status="ok",
        detail={"source": source, "spoken": bool(tts_res.get("ok")), "played": bool(play_res.get("played"))},
        cfg=config,
    )
    return {
        "ok": True,
        "query": clean_query,
        "reply": reply_text,
        "source": source,
        "memory_used": bool(memory_context),
        "tts": tts_res,
        "playback": play_res,
    }


def run_voice_loop(
    cfg: dict[str, Any] | None = None,
    *,
    speak: bool = True,
    play: bool = True,
    language: str | None = None,
    brain: GroqBrain | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], Any] | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
    stop_words: tuple[str, ...] = ("stop", "exit", "quit", "bye"),
) -> list[dict[str, Any]]:
    """Read lines in a loop, answer via GroqBrain, and speak replies until 'stop'."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    read_line = input_fn or input
    write_line = output_fn or print
    client = brain or GroqBrain(config)
    turns: list[dict[str, Any]] = []
    write_line("Jarvis voice loop ready. Type 'stop' to quit.")
    while True:
        assert_not_stopped(config, "voice loop turn")
        try:
            raw_line = read_line("YOU> ")
        except (EOFError, KeyboardInterrupt):
            break
        prompt = raw_line.strip()
        if not prompt:
            continue
        if prompt.lower() in stop_words:
            break
        res = answer_query(
            prompt,
            config,
            speak=speak,
            play=play,
            language=language,
            brain=client,
            subprocess_run=subprocess_run,
        )
        turns.append(res)
        write_line(f"JARVIS ({res['source']}): {res['reply']}")
    return turns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Voice-First & Text Assistant CLI")
    parser.add_argument("--probe", action="store_true", help="Inspect STT, Kokoro/Piper TTS, mic, and playback support")
    parser.add_argument("--text", type=str, help="Ask Jarvis once via text (optionally speaks reply aloud)")
    parser.add_argument("--loop", action="store_true", help="Read lines in a loop, answer via Groq, speak reply until 'stop'")
    parser.add_argument("--chat", action="store_true", help="Alias for interactive --loop mode")
    parser.add_argument("--audio", type=Path, help="Transcribe a WAV file and answer via voice/text")
    parser.add_argument("--ptt", action="store_true", help="Push-to-talk microphone mode (falls back cleanly to text)")
    parser.add_argument("--seconds", type=int, default=0, help="Fixed recording length in seconds for --ptt (0=Enter to stop)")
    parser.add_argument("--lang", type=str, choices=("en", "ar"), default=None, help="Hint STT/TTS language")
    parser.add_argument("--no-speak", action="store_true", help="Skip TTS synthesis")
    parser.add_argument("--no-play", action="store_true", help="Skip speaker playback after synthesizing WAV")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.probe:
        print(json.dumps(probe_voice_capabilities(cfg), indent=2))
        return 0

    speak = not args.no_speak
    play = speak and (not args.no_play)

    try:
        assert_not_stopped(cfg, "voice CLI")

        if args.text:
            res = answer_query(args.text, cfg, speak=speak, play=play, language=args.lang)
            print(f"JARVIS ({res['source']}): {res['reply']}")
            if res["tts"].get("wav_path"):
                print(f"[audio saved: {res['tts']['wav_path']}]")
            return 0

        if args.audio:
            stt = transcribe_audio(args.audio, cfg, language=args.lang)
            if not stt["ok"] or not stt["text"]:
                print(json.dumps({"ok": False, "stt": stt}, indent=2))
                return 1
            print(f"YOU ({stt.get('language')}): {stt['text']}")
            res = answer_query(stt["text"], cfg, speak=speak, play=play, language=args.lang or stt.get("language"))
            print(f"JARVIS ({res['source']}): {res['reply']}")
            return 0

        if args.ptt:
            wav_in = get_path(cfg, "data_dir") / "audio" / "ptt_input.wav"
            rec = record_push_to_talk(wav_in, cfg, seconds=(args.seconds or None))
            if rec.get("ok"):
                stt = transcribe_audio(wav_in, cfg, language=args.lang)
                if stt.get("ok") and stt.get("text"):
                    print(f"YOU: {stt['text']}")
                    res = answer_query(stt["text"], cfg, speak=speak, play=play, language=args.lang or stt.get("language"))
                    print(f"JARVIS ({res['source']}): {res['reply']}")
                    return 0
                print(f"Could not transcribe speech cleanly ({stt.get('error', 'empty speech')}). Falling back to text.")
            else:
                print(f"Microphone unavailable ({rec.get('error')}). Falling back to text mode.")
            args.chat = True

        if args.loop or args.chat or (not args.text and not args.audio):
            run_voice_loop(cfg, speak=speak, play=play, language=args.lang)
            return 0

    except (KillSwitchActiveError, LowMemoryError) as exc:
        print(f"HALTED: {exc}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

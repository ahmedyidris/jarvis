"""Voice-first STT/TTS + Push-to-Talk CLI for Jarvis.

Reuses the verified Chromebook fixes from ~/jarvis-x/code/{kokoro.js,tts_engine.py,stt_engine.py}:
- Local STT via faster-whisper ('tiny' default, 'base' fallback, int8 CPU, local_files_only first).
- Local TTS prefers Kokoro ONNX (kokoro-onnx + soundfile, cached lazily) using
  ~/jarvis/data/models/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}, falling back cleanly to
  piper-tts ('en_US-amy-medium', skipping Debian's /usr/bin/piper GTK app), then plain text.
- Clean text-first fallback (--text, --chat, --loop) and WAV mode (--audio) when mic/audio
  playback is unavailable inside restricted containers.
"""

from __future__ import annotations

import argparse
from array import array
from datetime import datetime, timezone
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import wave
from typing import Any, Callable

from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, get_user_home, load_config, setup_logger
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

DEFAULT_KOKORO_MODEL = "~/jarvis/data/models/kokoro/kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = "~/jarvis/data/models/kokoro/voices-v1.0.bin"
_KOKORO_CACHE: dict[tuple[str, str, int], Any] = {}

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_DIAGNOSE_PREFIXES = (
    "افحص الجهاز",
    "افحص",
    "diagnose",
    "check health",
    "system health",
)
_TASK_IMPERATIVES = (
    "اكتب مسودة",
    "شغّل",
    "شغل",
    "اعمل",
    "لخص",
    "احفظ",
    "تذكر",
    "queue",
    "run",
    "draft",
    "remember",
)
_INFO_HINTS = (
    "الطقس",
    "الحرارة",
    "weather",
    "forecast",
    "list clips",
    "list approvals",
)
_TASK_HINTS = _TASK_IMPERATIVES
_ACTION_HINTS = _INFO_HINTS + _TASK_HINTS  # backward compat


def classify_query(text: str) -> str:
    """Classify a voice/dashboard query into 'diagnose', 'task', 'info', or 'model'."""
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return "model"
    q_lower = raw.lower()
    trimmed = re.sub(
        r"^\s*(?:(?:يا\s+)?(?:جارفيس|jarvis)[،,:!\s]+)?(?:(?:لو\s+سمحت|من\s+فضلك)[،,\s]+)?",
        "",
        q_lower,
        flags=re.IGNORECASE,
    ).strip()

    for prefix in _DIAGNOSE_PREFIXES:
        if re.match(rf"^{re.escape(prefix)}(?:$|[\s،,:؛.!?])", trimmed):
            return "diagnose"

    for verb in _TASK_IMPERATIVES:
        if re.match(rf"^{re.escape(verb)}(?:$|[\s،,:؛.!?])", trimmed):
            return "task"

    for hint in _INFO_HINTS:
        if hint in q_lower:
            return "info"

    return "model"


def _matches_task_hint(q_lower: str) -> bool:
    """Match explicit start-of-command task imperatives via unified classify_query."""
    return classify_query(q_lower) == "task"


def is_voice_layer_enabled(cfg: dict[str, Any] | None = None) -> bool:
    """Return True only when config voice.enabled is explicitly turned on (False by default)."""
    if not isinstance(cfg, dict):
        return False
    voice_cfg = cfg.get("voice")
    if not isinstance(voice_cfg, dict):
        return False
    return bool(voice_cfg.get("enabled", False))


def extract_wake_command(text: str, wake_word: str | None) -> tuple[bool, str]:
    """Match an optional wake-word prefix; returns (matched, remaining_command)."""
    clean_text = (text or "").strip()
    wake_clean = re.sub(r"[^\w\s]", "", (wake_word or "").lower()).strip()
    if not wake_clean:
        return True, clean_text
    norm_text = re.sub(r"[^\w\s]", "", clean_text.lower()).strip()
    if norm_text == wake_clean:
        return True, ""
    if norm_text.startswith(wake_clean + " "):
        wake_tokens = wake_clean.split()
        raw_tokens = clean_text.split()
        if len(raw_tokens) >= len(wake_tokens):
            rem = " ".join(raw_tokens[len(wake_tokens):]).lstrip(" ,.:;-!?")
            return True, rem.strip()
        return True, norm_text[len(wake_clean):].strip()
    return False, ""


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def _is_arabic_lang(language: str | None) -> bool:
    clean = (language or "").strip().lower().replace("_", "-")
    return clean in ("ar", "ara", "arabic") or clean.startswith("ar-")


def _package_available(mod_name: str) -> bool:
    if mod_name in sys.modules:
        return sys.modules[mod_name] is not None
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ValueError, ImportError):
        return False


def resolve_piper_binary() -> str | None:
    """Locate the real piper-tts binary without picking Debian's /usr/bin/piper GTK app."""
    user_home = get_user_home()
    candidates = [
        Path(sys.executable).parent / "piper",
        user_home / "venv-ai" / "bin" / "piper",
        user_home / ".local" / "bin" / "piper",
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

    is_ar = _is_arabic_lang(language) or (language is None and contains_arabic(text))
    ar_default = str(voice_cfg.get("piper_arabic_voice", ""))
    en_default = str(voice_cfg.get("piper_voice", "en_US-amy-medium"))

    preferred_names: list[str] = []
    if voice_override:
        preferred_names.append(voice_override)
    preferred_names.append(ar_default if is_ar else en_default)
    for name in preferred_names:
        onnx = voices_dir / f"{name}.onnx"
        cfg_json = voices_dir / f"{name}.onnx.json"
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
    from jarvis.engines import egtts as egtts_engine

    egtts_ok, egtts_reason = egtts_engine.is_available(config)
    recorder = next((b for b in ("arecord", "pw-record", "parec") if shutil.which(b)), None)
    player = next((b for b in ("aplay", "pw-play", "paplay", "ffplay") if shutil.which(b)), None)
    stt_available = _package_available("faster_whisper")
    kokoro_pkg = _package_available("kokoro_onnx") and _package_available("soundfile")

    return {
        "voice_layer_enabled": is_voice_layer_enabled(config),
        "stt_provider": str(voice_cfg.get("stt_provider", "groq")),
        "stt_language": str(voice_cfg.get("stt_language", "auto")),
        "groq_stt_model": str(voice_cfg.get("groq_stt_model", "whisper-large-v3")),
        "stt_package_installed": stt_available,
        "stt_model": voice_cfg.get("stt_model", "tiny"),
        "preferred_tts": voice_cfg.get("tts_engine", "kokoro"),
        "kokoro_packages_installed": kokoro_pkg,
        "kokoro_model_ready": str(kokoro_paths[0]) if kokoro_paths else None,
        "egtts_ready": egtts_ok,
        "egtts_status": egtts_reason,
        "piper_binary": piper_bin,
        "piper_voice_ready": str(piper_voice[0]) if piper_voice else None,
        "recorder_binary": recorder,
        "player_binary": player,
        "snd_devices_present": Path("/dev/snd").is_dir(),
        "mic_required": False,
    }


def get_voice_status_summary(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return concise, non-secret voice/ASR readiness summary without loading heavy weights."""
    config = cfg or load_config()
    caps = probe_voice_capabilities(config)
    piper_ar = resolve_piper_voice("أهلا", config, language="ar")

    ready_tts: list[str] = []
    if caps.get("kokoro_packages_installed") and caps.get("kokoro_model_ready"):
        ready_tts.append("kokoro")
    if caps.get("egtts_ready"):
        ready_tts.append("egtts")
    if caps.get("piper_binary") and caps.get("piper_voice_ready"):
        ready_tts.append("piper")

    ready_stt: list[str] = []
    if caps.get("stt_provider"):
        ready_stt.append(str(caps["stt_provider"]))
    if caps.get("stt_package_installed"):
        ready_stt.append("faster-whisper")

    audio_hw = bool(caps.get("recorder_binary") and caps.get("snd_devices_present"))
    ar_ready = bool(caps.get("egtts_ready") or (caps.get("piper_binary") and piper_ar))
    return {
        "voice_layer_enabled": bool(caps.get("voice_layer_enabled")),
        "stt_provider": str(caps.get("stt_provider") or "groq"),
        "stt_language": str(caps.get("stt_language") or "auto"),
        "stt_backends": ready_stt or ["none"],
        "preferred_tts": str(caps.get("preferred_tts") or "kokoro"),
        "ready_tts": ready_tts,
        "arabic_tts_ready": ar_ready,
        "audio_mode": "mic+speaker" if audio_hw else "headless/text",
    }


def format_voice_status_line(voice_summary: dict[str, Any] | None) -> str:
    """Format single-line voice readiness summary for ./jarvis-status."""
    st = voice_summary or {}
    layer = "on" if st.get("voice_layer_enabled") else "off"
    stt = str(st.get("stt_provider") or "groq")
    stt_lang = str(st.get("stt_language") or "auto")
    pref = str(st.get("preferred_tts") or "kokoro")
    ready = ",".join(st.get("ready_tts") or []) or "text_only"
    ar_txt = "ar=ready" if st.get("arabic_tts_ready") else "ar=text_only"
    audio = str(st.get("audio_mode") or "headless/text")
    return f"Voice: layer={layer} | stt={stt}({stt_lang}) | tts={pref} (ready={ready}, {ar_txt}) | audio={audio}"


def _transcribe_groq_voice(
    audio_source: Path | bytes,
    config: dict[str, Any],
    *,
    language: str | None = None,
) -> dict[str, Any]:
    """Run Groq whisper-large-v3 STT for voice turns, reusing jarvis.asr_groq key lookup."""
    from jarvis.asr_groq import normalize_language, resolve_asr_language, transcribe_groq

    voice_cfg = config.get("voice", {})
    groq_model = str(voice_cfg.get("groq_stt_model", "whisper-large-v3"))
    resolved_lang = normalize_language(language) if language is not None else resolve_asr_language(config, scope="voice")
    meta: dict[str, Any] = {}
    if isinstance(audio_source, (bytes, bytearray)):
        with tempfile.TemporaryDirectory(prefix="jarvis_voice_stt_") as tmp_dir:
            wav_path = Path(tmp_dir) / "input.wav"
            wav_path.write_bytes(bytes(audio_source))
            segs, used_model = transcribe_groq(
                wav_path,
                cfg=config,
                language=resolved_lang,
                model=groq_model,
                meta_out=meta,
                scope="voice",
            )
    else:
        segs, used_model = transcribe_groq(
            Path(audio_source),
            cfg=config,
            language=resolved_lang,
            model=groq_model,
            meta_out=meta,
            scope="voice",
        )
    text = str(meta.get("text") or " ".join(str(s.get("text", "")).strip() for s in segs)).strip()
    if not text:
        raise RuntimeError("Groq STT returned empty transcript")
    out_lang = normalize_language(meta.get("language")) or resolved_lang or ("ar" if contains_arabic(text) else "en")
    return {
        "ok": True,
        "text": text,
        "model": used_model,
        "language": out_lang,
        "provider": "groq",
    }


def transcribe_audio(
    audio_source: Path | bytes,
    cfg: dict[str, Any] | None = None,
    *,
    language: str | None = None,
    ram_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Transcribe speech cleanly via Groq STT (if enabled) or local faster-whisper."""
    config = cfg or load_config()
    assert_not_stopped(config, "voice transcription")
    require_ram_headroom(config, job_name="voice_stt", meminfo_override=ram_override)
    logger = setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log")

    if not isinstance(audio_source, (bytes, bytearray)):
        audio_path = Path(audio_source)
        if not audio_path.is_file():
            return {"ok": False, "text": "", "model": None, "language": None, "error": f"Audio file not found: {audio_path}"}

    from jarvis.asr_groq import normalize_language, resolve_asr_language

    effective_lang = normalize_language(language) if language is not None else resolve_asr_language(config, scope="voice")
    voice_cfg = config.get("voice", {})
    if is_voice_layer_enabled(config) and str(voice_cfg.get("stt_provider", "groq")).lower() == "groq":
        try:
            return _transcribe_groq_voice(audio_source, config, language=effective_lang)
        except Exception as exc:
            logger.warning("Groq voice STT failed (%s); falling back to local faster-whisper", redact_text(str(exc)))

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
    segments, info = model.transcribe(
        source_arg,
        beam_size=1,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        language=effective_lang,
        condition_on_previous_text=False,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )
    raw_prob = getattr(info, "language_probability", None)
    prob_display = f"{raw_prob:.2f}" if isinstance(raw_prob, (int, float)) else raw_prob
    logger.info(
        "STT transcribe model=%s info.language=%s info.language_probability=%s",
        used_model,
        getattr(info, "language", None),
        prob_display,
    )
    seg_list = list(segments)
    det_lang = getattr(info, "language", language)
    if effective_lang is None and isinstance(audio_source, (bytes, bytearray)):
        from jarvis.bilingual_voice import refine_bilingual_transcript
        text, det_lang = refine_bilingual_transcript(model, bytes(audio_source), seg_list, info)
    else:
        text = " ".join((seg.text or "").strip() for seg in seg_list).strip()
    return {
        "ok": True,
        "text": text,
        "model": used_model,
        "language": det_lang,
    }


def normalize_tts_pronunciation(text: str) -> str:
    """Normalize acronyms and brand names so TTS engines pronounce them naturally."""
    import re
    out = re.sub(r"\bJ\.?A\.?R\.?V\.?I\.?S\.?\b", "Jarvis", text, flags=re.IGNORECASE)
    return out


def cap_chatterbox_text(text: str, max_chars: int = 180) -> tuple[str, bool]:
    """Cap spoken text for Chatterbox at a clean sentence or clause boundary."""
    import re

    raw = str(text or "")
    if max_chars <= 0:
        return raw, False
    stripped = raw.strip()
    if not stripped or len(stripped) <= max_chars:
        return raw, False

    norm = stripped.replace("\u202f", " ").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in re.split(r"\r?\n+", norm)]
    lines = [ln for ln in lines if ln]
    if not lines:
        return raw, False

    units: list[str] = []
    for ln in lines:
        parts = [p.strip() for p in re.findall(r".+?(?:[.!?؟؛]+(?=\s|$)|$)", ln) if p.strip()]
        units.extend(parts)

    kept: list[str] = []
    total = 0
    for u in units:
        add = len(u) if not kept else (len(u) + 1)
        if total + add <= max_chars:
            kept.append(u)
            total += add
        else:
            break

    if kept:
        out = " ".join(kept).strip()
        was_trunc = len(kept) < len(units)
        return (out, was_trunc) if out else (raw, False)

    # First sentence exceeds max_chars: cut at Arabic/English clause or word boundary.
    first = units[0]
    head = first[: max_chars + 1]
    min_clause = max(40, max_chars // 3)
    cut = -1
    for m in reversed(list(re.finditer(r"[،,;؛:—]", head))):
        if m.start() >= min_clause:
            cut = m.start()
            break
    if cut < 0:
        sp = head.rfind(" ")
        cut = sp if sp > 0 else max_chars
    out = first[:cut].rstrip(" \t،,;؛:—-").strip()
    if not out:
        out = first[:max_chars].strip()
    return out, True



# --- Egyptian colloquial voice prompt & pre-TTS cleanup (180-char cap) ---
VOICE_SYSTEM_PROMPT_AR = """أنت جارفيس، مساعد صوتي مباشر وعملي بالعامية المصرية (لهجة القاهرة والجيزة).
قواعد الرد الصوتي:
- اكتب جملة أو جملتين قصيرتين فقط، كأنك تتكلم شفهيًا لا تكتب مقالًا.
- ممنوع الترقيم (1. 2. - *)، والرموز التعبيرية، والروابط، والأقواس، والتشكيل الثقيل.
- تجنب الفصحى الرسمية (مثل: إن، ذلك، سوف، يمكن القول، يُعد). استخدم مفردات يومية مثل: دلوقتي، عايز، محتاج، علشان، مفيش، بالظبط.
- لو في مصطلح تقني إنجليزي شائع جدًا في الكلام اليومي (مثل Git أو API)، اتركه مختصرًا بدون شرح طويل.

أمثلة:
المستخدم: إزاي أبدأ يومي؟
الرد: ابدأ بأهم مهمة لمدة خمسة وأربعين دقيقة قبل ما تفتح الإشعارات، وبعدها خد بريك قصير.

المستخدم: السما زرقا ليه؟
الرد: عشان الهوا بيشتت الأطوال الموجية القصيرة من ضوء الشمس أكتر من باقي الألوان."""

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+[.)])\s+")
_BIDI_WS_RE = re.compile(r"[\u200e\u200f\u00a0\u202f]+")
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+")


def get_voice_system_prompt(language: str | None = None, voice: str | None = None) -> str | None:
    """Return the Egyptian colloquial voice prompt for Arabic/clone turns, else None."""
    lang = (language or "").strip().lower()
    v = (voice or "").strip().lower()
    if lang.startswith("ar") or v == "ahmed-clone-ar":
        return VOICE_SYSTEM_PROMPT_AR
    return None


def prepare_chatterbox_spoken_text(
    text: str,
    *,
    language: str = "ar",
    max_chars: int = 180,
) -> tuple[str, dict[str, int | bool]]:
    """Clean text for Chatterbox TTS without altering the full UI reply."""
    raw = str(text or "")
    input_chars = len(raw)

    s = _CODE_FENCE_RE.sub(" ", raw)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub(" ", s)
    s = _LIST_PREFIX_RE.sub("", s)
    s = _EMOJI_RE.sub(" ", s)
    s = s.replace("`", "").replace("**", "").replace("__", "")
    s = re.sub(r"\(([^()]+)\)", r" \1 ", s)
    s = _BIDI_WS_RE.sub(" ", s)

    if (language or "").strip().lower().startswith("ar"):
        s = s.replace("؛", "،").replace("—", "، ").replace("–", "، ")
        s = re.sub(r"(\d+)\s*%", r"\1 في المية", s)
        s = re.sub(r"(\d+)\s*°\s*[Cc]\b", r"\1 درجة مئوية", s)

    s = re.sub(r"\s+", " ", s).strip()

    if "cap_chatterbox_text" in globals() and callable(globals()["cap_chatterbox_text"]):
        capped, truncated = cap_chatterbox_text(s, max_chars=max_chars)
    else:
        truncated = len(s) > max_chars
        capped = s[:max_chars]

    capped = str(capped or "").strip()
    meta = {
        "input_chars": input_chars,
        "spoken_chars": len(capped),
        "truncated": bool(truncated or len(capped) < len(s)),
    }
    return capped, meta
def synthesize_with_chatterbox(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize cloned Egyptian Arabic via local Chatterbox worker (port 8001) if running."""
    import json
    import urllib.request

    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    worker_url = str(voice_cfg.get("chatterbox_url", "http://127.0.0.1:8001")).rstrip("/")
    timeout_sec = float(voice_cfg.get("chatterbox_timeout_sec", 90.0))
    use_clone = bool(voice_cfg.get("chatterbox_clone", True))
    try:
        max_chars = int(voice_cfg.get("chatterbox_max_chars", 180))
    except (TypeError, ValueError):
        max_chars = 180
    spoken_text, prep_meta = prepare_chatterbox_spoken_text(text, language="ar", max_chars=max_chars)
    was_truncated = bool(prep_meta.get("truncated", False))

    try:
        health_req = urllib.request.Request(f"{worker_url}/health", method="GET")
        with urllib.request.urlopen(health_req, timeout=1.5) as hresp:
            health_data = json.loads(hresp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "engine": "chatterbox", "wav_path": None, "reason": f"Chatterbox worker offline: {exc}"}

    # Verify the worker's loaded reference matches the pinned sha256.
    pin_raw = str(voice_cfg.get("chatterbox_ref_sha_pin") or "").strip()
    if pin_raw:
        repo_root = Path(__file__).resolve().parent.parent
        pin_path = Path(os.path.expanduser(pin_raw))
        if not pin_path.is_absolute():
            pin_path = repo_root / pin_path
        if pin_path.is_file() and isinstance(health_data, dict):
            parts = pin_path.read_text(encoding="utf-8").strip().split()
            expected = parts[0].lower() if parts else ""
            reported = str(health_data.get("ref_sha256") or "").strip().lower()
            if expected and reported and not expected.startswith(reported):
                setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log").warning(
                    "Chatterbox ref_sha256 mismatch: worker=%s pin=%s",
                    reported, expected[:len(reported)],
                )
                return {
                    "ok": False,
                    "engine": "chatterbox",
                    "voice": "ahmed-clone-ar",
                    "wav_path": None,
                    "strict_clone": True,
                    "reason": f"ref_sha256 mismatch: worker={reported} pin={expected[:len(reported)]}",
                }

    try:
        payload = json.dumps({"text": spoken_text, "clone": use_clone, "reference_path": str(voice_cfg.get("chatterbox_ref") or "")}).encode("utf-8")
        req = urllib.request.Request(
            f"{worker_url}/synthesize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            wav_bytes = resp.read()
        if wav_bytes and len(wav_bytes) > 44:
            out_wav_path.write_bytes(wav_bytes)
            res: dict[str, Any] = {"ok": True, "engine": "chatterbox", "voice": "ahmed-clone-ar", "wav_path": str(out_wav_path)}
            if was_truncated:
                res["truncated"] = True
                res["spoken_chars"] = len(spoken_text)
                res["input_chars"] = len(text)
            return res
        return {"ok": False, "engine": "chatterbox", "wav_path": None, "reason": "Chatterbox returned empty WAV"}
    except Exception as exc:
        return {"ok": False, "engine": "chatterbox", "wav_path": None, "reason": str(exc)}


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
    default_klang = "en-gb" if k_voice.startswith(("bm_", "bf_")) else str(voice_cfg.get("kokoro_lang", "en-us"))
    k_lang = str(lang_override or default_klang)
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


def synthesize_with_edge_tts(
    text: str,
    out_wav_path: Path,
    voice: str = "ar-EG-SalmaNeural",
) -> dict[str, Any]:
    """Synthesize natural Arabic speech via edge-tts and convert MP3 to 24kHz mono WAV."""
    import asyncio, shutil, subprocess, tempfile
    try:
        import edge_tts
    except ImportError as exc:
        return {"ok": False, "engine": "edge_tts", "wav_path": None, "reason": f"edge-tts missing: {exc}"}
    if not shutil.which("ffmpeg"):
        return {"ok": False, "engine": "edge_tts", "wav_path": None, "reason": "ffmpeg missing"}

    out_wav_path = Path(out_wav_path)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = Path(tmp.name)
    try:
        async def _run() -> None:
            comm = edge_tts.Communicate(text, voice)
            await comm.save(str(mp3_path))
        asyncio.run(_run())
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path), "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(out_wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if out_wav_path.is_file() and out_wav_path.stat().st_size > 0:
            return {"ok": True, "engine": "edge_tts", "voice": voice, "wav_path": str(out_wav_path)}
        return {"ok": False, "engine": "edge_tts", "wav_path": None, "reason": "empty wav"}
    except Exception as exc:
        return {"ok": False, "engine": "edge_tts", "wav_path": None, "reason": str(exc)}
    finally:
        mp3_path.unlink(missing_ok=True)


def synthesize_speech(
    text: str,
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    voice_override: str | None = None,
    language: str | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Synthesize speech: Kokoro ONNX, then egtts for Arabic, then Piper, then plain text."""
    config = cfg or load_config()
    assert_not_stopped(config, "voice synthesis")
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    clean_text = normalize_tts_pronunciation(redact_text(text)).strip()
    if not clean_text:
        return {"ok": False, "engine": "none", "wav_path": None, "reason": "empty text"}

    voice_cfg = config.get("voice", {})
    strict_clone = bool(voice_cfg.get("strict_clone", False)) or voice_override == "ahmed-clone-ar"

    # Neural overrides must not bypass STOP, redaction, or strict_clone.
    if voice_override and str(voice_override).endswith("Neural"):
        if strict_clone:
            setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log").warning(
                "TTS ok=False engine=edge_tts voice=%s strict_clone=True reason=Neural override rejected",
                voice_override,
            )
            return {
                "ok": False,
                "engine": "edge_tts",
                "voice": voice_override,
                "wav_path": None,
                "strict_clone": True,
                "reason": "Neural override rejected under strict_clone",
            }
        return synthesize_with_edge_tts(clean_text, out_wav_path, voice=str(voice_override))
    if strict_clone:
        cb_res = synthesize_with_chatterbox(clean_text, out_wav_path, config)
        v_logger = setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log")
        wav_bytes = 0
        if cb_res.get("ok") and cb_res.get("wav_path"):
            p = Path(str(cb_res["wav_path"]))
            wav_bytes = p.stat().st_size if p.is_file() else 0
            cb_res["wav_bytes"] = wav_bytes
            cb_res["strict_clone"] = True
            trunc_note = (
                f" truncated=True spoken_chars={cb_res.get('spoken_chars')} input_chars={cb_res.get('input_chars')}"
                if cb_res.get("truncated")
                else ""
            )
            v_logger.info(
                "TTS ok=True engine=%s voice=%s wav_bytes=%d strict_clone=True%s",
                cb_res.get("engine"),
                cb_res.get("voice"),
                wav_bytes,
                trunc_note,
            )
            return cb_res
        cb_reason = str(cb_res.get("reason") or "Chatterbox clone unavailable")
        v_logger.warning(
            "TTS ok=False engine=chatterbox voice=ahmed-clone-ar wav_bytes=0 strict_clone=True reason=%s",
            redact_text(cb_reason),
        )
        return {
            "ok": False,
            "engine": "chatterbox",
            "voice": "ahmed-clone-ar",
            "wav_path": None,
            "wav_bytes": 0,
            "strict_clone": True,
            "reason": cb_reason,
        }

    if voice_cfg.get("bilingual_stitch", True) and voice_override is None:
        from jarvis.bilingual_voice import synthesize_bilingual
        bi = synthesize_bilingual(clean_text, out_wav_path, config, synthesize_speech, subprocess_run=subprocess_run)
        if bi: return bi
    is_ar = _is_arabic_lang(language) or contains_arabic(clean_text)
    kokoro_voice_override = voice_override if voice_override and "_" in voice_override and not voice_override.startswith("en_") else None
    kokoro_lang_override: str | None = None
    piper_voice_override = voice_override

    if is_voice_layer_enabled(config):
        if is_ar:
            from jarvis.arabic_text import prepare as prepare_arabic_tts

            clean_text = prepare_arabic_tts(clean_text) or clean_text
        if voice_override is None and (voice_cfg.get("accent") or voice_cfg.get("gender") or (language and "-" in str(language))):
            from jarvis.voice_router import resolve_voice

            routed = resolve_voice(
                language or ("ar" if is_ar else "en"),
                voice_cfg.get("accent") or None,
                voice_cfg.get("gender") or None,
                cfg=config,
            )
            if routed.get("matched"):
                if routed.get("engine") == "piper" and ("_" in str(routed.get("voice", "")) or "-" in str(routed.get("voice", ""))):
                    if "_" in str(routed.get("voice", "")) or str(routed.get("voice", "")).startswith("ar-AE"):
                        piper_voice_override = str(routed["voice"])
                if not is_ar and routed.get("accent") in ("uk", "gb", "british"):
                    kokoro_voice_override = "bm_george"
                    kokoro_lang_override = "en-gb"

    kokoro_reason = ""
    if (not is_ar) and voice_cfg.get("tts_engine", "kokoro") != "piper":
        kokoro_res = synthesize_with_kokoro(
            clean_text,
            out_wav_path,
            config,
            voice_override=kokoro_voice_override,
            lang_override=kokoro_lang_override,
        )
        if kokoro_res.get("ok"):
            return kokoro_res
        kokoro_reason = str(kokoro_res.get("reason", "Kokoro failed"))

    chatterbox_reason = ""
    if is_ar and voice_cfg.get("chatterbox_enabled", False):
        cb_res = synthesize_with_chatterbox(clean_text, out_wav_path, config)
        if cb_res.get("ok"):
            return cb_res
        chatterbox_reason = str(cb_res.get("reason", "Chatterbox unavailable"))

    egtts_reason = ""
    if is_ar and voice_cfg.get("egtts_enabled", True):
        from jarvis.engines import egtts as egtts_engine

        egtts_res = egtts_engine.synthesize_wav(clean_text, out_wav_path, config)
        if egtts_res.get("ok"):
            return egtts_res
        egtts_reason = str(egtts_res.get("reason", "EGTTS unavailable"))

    piper_res = synthesize_with_piper(
        clean_text,
        out_wav_path,
        config,
        voice_override=piper_voice_override,
        language=language,
        subprocess_run=subprocess_run,
    )
    if piper_res.get("ok"):
        return piper_res

    logger = setup_logger("jarvis.voice", get_path(config, "logs_dir") / "voice.log")
    logger.warning(
        "TTS unavailable (kokoro=%s, egtts=%s, piper=%s); falling back to plain text.",
        kokoro_reason or "skipped",
        egtts_reason or "skipped",
        piper_res.get("reason", "unavailable"),
    )
    return {
        "ok": False,
        "engine": "text_only",
        "wav_path": None,
        "reason": "Kokoro, egtts, and Piper unavailable; falling back to plain text.",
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


def _chunk_rms(pcm_bytes: bytes) -> float:
    """Compute 16-bit signed PCM RMS amplitude without external audio libs."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _stdin_keypress_ready() -> bool:
    """Return True if an interactive TTY user pressed Enter without failing non-TTY/pytest stdin."""
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if ready:
            sys.stdin.readline()
            return True
    except (OSError, ValueError, io.UnsupportedOperation):
        return False
    return False


def record_voice_turn(
    out_wav_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    silence_threshold: float = 350.0,
    silence_seconds: float = 1.5,
    max_seconds: float = 15.0,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    keypress_fn: Callable[[], bool] | None = None,
    output_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Record 16kHz mono PCM via arecord until trailing silence or a keypress, then write WAV."""
    config = cfg or load_config()
    assert_not_stopped(config, "microphone voice turn")
    voice_cfg = config.get("voice", {})
    sample_rate = int(voice_cfg.get("sample_rate", 16000))
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    write_line = output_fn or print
    check_key = keypress_fn or _stdin_keypress_ready

    arecord = shutil.which("arecord")
    if not arecord:
        return {"ok": False, "error": "arecord not found; install alsa-utils or use --loop mode."}

    chunk_seconds = 0.1
    chunk_bytes = int(sample_rate * 2 * chunk_seconds)
    max_chunks = max(1, int(max_seconds / chunk_seconds))
    silence_chunks_needed = max(1, int(round(silence_seconds / chunk_seconds)))

    cmd = [arecord, "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
    write_line("Listening... (speak, then pause or press [Enter] to send)")
    try:
        proc = popen_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        return {"ok": False, "error": f"Unable to open microphone: {exc}"}

    pcm_frames: list[bytes] = []
    heard_speech = False
    silent_run = 0
    stopped_by = "eof"
    try:
        for idx in range(max_chunks):
            if check_key():
                stopped_by = "keypress"
                break
            chunk = proc.stdout.read(chunk_bytes) if proc.stdout else b""
            if not chunk:
                stopped_by = "eof"
                break
            pcm_frames.append(chunk)
            if _chunk_rms(chunk) >= silence_threshold:
                heard_speech = True
                silent_run = 0
            elif heard_speech:
                silent_run += 1
                if silent_run >= silence_chunks_needed:
                    stopped_by = "silence"
                    break
            if idx == max_chunks - 1:
                stopped_by = "max_duration"
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    raw_audio = b"".join(pcm_frames)
    if not raw_audio or len(raw_audio) < chunk_bytes:
        stderr = ""
        if getattr(proc, "stderr", None):
            try:
                stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
            except Exception:
                stderr = ""
        return {"ok": False, "error": stderr or "Recorded clip was empty or mic is muted."}

    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_audio)

    return {"ok": True, "wav_path": str(out_wav_path), "stopped_by": stopped_by}


def _offline_voice_answer(query: str, memory_context: str, core_summary: str = "", error_detail: str = "") -> str:
    parts: list[str] = []
    if core_summary:
        parts.append(core_summary)
    elif memory_context:
        first_line = memory_context.splitlines()[0].lstrip("- ").strip()
        parts.append(f"From my memory: {first_line}")
    elif error_detail and "not configured" not in error_detail.lower() and "no api keys" not in error_detail.lower():
        parts.append(f"It didn't work: {error_detail}")
    else:
        parts.append(
            f"I am currently in offline mode without a Groq key, so I cannot reason dynamically on '{query[:60]}'."
        )
    if "not configured" in error_detail.lower() or not error_detail:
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

    classification = classify_query(clean_query)
    core_summary = ""
    queued_task_reply: str | None = None
    if classification == "task":
        from jarvis import queue as _task_queue
        from jarvis.statemachine import TaskStateMachine
        _task = _task_queue.add(clean_query, cfg=config)
        _sm_db = get_path(config, "data_dir") / "tasks.db"
        _sm_row = TaskStateMachine(_sm_db).create_task(
            clean_query,
            reason=f"voice_enqueue:{_task['id']}",
        )
        _task_queue.mark_bridged(_task["id"], _sm_row["id"], cfg=config)
        if contains_arabic(clean_query) or _is_arabic_lang(language):
            core_summary = f"تم وضع المهمة في قائمة الانتظار: {_task['id']}."
            queued_task_reply = core_summary
        else:
            core_summary = f"Queued as task {_task['id']}."
            queued_task_reply = core_summary
    elif classification == "info":
        core = JarvisCore(config, brain=brain)
        core_out = core.run_goal(clean_query, enqueue=False)
        core_summary = f"Completed task ({core_out['status']}) using {len(core_out['results'])} step(s)."

    client = brain or GroqBrain(config)
    is_ar = _is_arabic_lang(language) or contains_arabic(clean_query)
    diag_out: dict[str, Any] | None = None
    if classification == "diagnose":
        from jarvis.diagnostics import handle_voice_diagnostic
        diag_out = handle_voice_diagnostic(clean_query, config, is_ar=is_ar)
    lang_rule = (
        VOICE_SYSTEM_PROMPT_AR
        if is_ar
        else "Reply in 1 to 2 short, blunt spoken sentences. No markdown, no bullet lists, no flattery, no closing offer of help."
    )
    _bc = config.get("brain") or {}
    _order = [str(p) for p in (_bc.get("provider_order") or ("groq", "gemini", "openrouter", "local"))]
    _order_str = " -> ".join(_order)
    _primary_model = str(_bc.get("primary_model") or "openai/gpt-oss-120b")
    _fallback_model = str(_bc.get("fallback_model") or "openai/gpt-oss-20b")
    _gem_model = str(_bc.get("gemini_model") or "gemini-3.5-flash")
    _or_model = str(_bc.get("openrouter_model") or "google/gemma-4-31b-it:free")
    _local_model = str(_bc.get("ollama_model") or "qwen3.5:4b")
    _runtime_facts = (
        " Ground truth about you (never contradict): you are Jarvis running on Ahmed's Chromebook. "
        f"Configured provider order: {_order_str} "
        f"(groq '{_primary_model}'/'{_fallback_model}', gemini '{_gem_model}', openrouter '{_or_model}', local Ollama '{_local_model}'). "
        "Answers come from a cloud provider in that order unless local Ollama answered; never claim to run locally when a cloud provider answers, "
        "and the interface shows which provider and model answered each turn. "
        "You are NOT GPT-4o and NOT an OpenAI model — never claim to be GPT-4o or give a knowledge cutoff. "
        "When you do not know, say so plainly (in Arabic: مش عارف). "
        "Capabilities: local memory/RAG, task queue + state machine (enqueues run via daemon), system health, weather skill, "
        "URL watcher, file intel, digest generation. Posting, spending, and logins require explicit approval via the approvals gate."
    )
    sys_prompt = (
        "You are J.A.R.V.I.S., speaking directly as Ahmed's assistant — blunt, practical, zero corporate filler. "
        + lang_rule + _runtime_facts
    )
    user_prompt = clean_query
    if memory_context:
        user_prompt += f"\n\nMemory context:\n{memory_context}"
    if core_summary:
        user_prompt += f"\n\nAction result:\n{core_summary}"

    reply_provider = ""
    reply_model = ""
    reply_error = ""
    if diag_out is not None:
        reply_text, source = diag_out["reply"], "local_diagnostics"
        reply_provider, reply_model = "local", "diagnostics"
    elif queued_task_reply is not None:
        reply_text, source = queued_task_reply, "voice_sm_bridge"
        reply_provider, reply_model = "local", "task_queue"
    else:
        brain_res = client.chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}], max_tokens=2048)
        if brain_res.ok and brain_res.content:
            reply_text = brain_res.content
            prov = brain_res.provider if isinstance(getattr(brain_res, "provider", None), str) and brain_res.provider else "groq"
            reply_provider = prov
            reply_model = str(brain_res.model or "")
            source = f"{prov}:{brain_res.model}"
        else:
            reply_error = redact_text(str(getattr(brain_res, "error", "") or "all providers unavailable"))
            reply_provider = str(getattr(brain_res, "provider", None) or "offline")
            reply_model = str(getattr(brain_res, "model", None) or "")
            reply_text = _offline_voice_answer(clean_query, memory_context, core_summary=core_summary, error_detail=reply_error)
            source = "offline_memory_fallback"

    tts_res: dict[str, Any] = {"ok": False, "engine": "skipped", "wav_path": None, "wav_bytes": 0}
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
        if tts_res.get("ok") and tts_res.get("wav_path"):
            p = Path(str(tts_res["wav_path"]))
            tts_res["wav_bytes"] = p.stat().st_size if p.is_file() else 0
        if play and tts_res.get("ok") and tts_res.get("wav_path"):
            play_res = play_audio_file(Path(tts_res["wav_path"]))

    append_action(
        action="voice_turn",
        risk_level="safe_local",
        status="ok",
        detail={
            "source": source,
            "provider": reply_provider,
            "model": reply_model,
            "engine": tts_res.get("engine"),
            "wav_bytes": int(tts_res.get("wav_bytes") or 0),
            "spoken": bool(tts_res.get("ok")),
            "played": bool(play_res.get("played")),
        },
        cfg=config,
    )
    out_payload: dict[str, Any] = {
        "ok": True,
        "query": clean_query,
        "reply": reply_text,
        "source": source,
        "provider": reply_provider,
        "model": reply_model,
        "memory_used": bool(memory_context),
        "tts": tts_res,
        "playback": play_res,
        "diagnostic": diag_out,
    }
    if reply_error:
        out_payload["error"] = reply_error
    return out_payload


def _is_stop_command(text: str, stop_words: tuple[str, ...]) -> bool:
    normalized = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
    return normalized in stop_words


def run_voice_loop(
    cfg: dict[str, Any] | None = None,
    *,
    voice: bool = False,
    speak: bool = True,
    play: bool = True,
    language: str | None = None,
    brain: GroqBrain | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], Any] | None = None,
    record_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
    stop_words: tuple[str, ...] = ("stop", "exit", "quit", "bye"),
) -> list[dict[str, Any]]:
    """Run text (--loop) or microphone (--voice) conversation loop until 'stop'."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    read_line = input_fn or input
    write_line = output_fn or print
    client = brain or GroqBrain(config)
    turns: list[dict[str, Any]] = []

    if voice:
        rec_callable = record_fn or record_voice_turn
        stt_callable = transcribe_fn or transcribe_audio
        wav_in = get_path(config, "data_dir") / "audio" / "voice_turn_input.wav"
        write_line("Jarvis microphone loop ready. Say 'stop' (or Ctrl+C) to quit.")
        while True:
            assert_not_stopped(config, "voice microphone turn")
            try:
                rec = rec_callable(wav_in, config)
            except KeyboardInterrupt:
                break
            if not rec.get("ok"):
                write_line(f"Microphone stopped ({rec.get('error', 'unavailable')}).")
                break
            stt = stt_callable(Path(rec.get("wav_path", wav_in)), config, language=language)
            if not stt.get("ok"):
                write_line(f"Transcription stopped ({stt.get('error', 'stt failed')}).")
                break
            prompt = str(stt.get("text") or "").strip()
            if not prompt:
                continue
            write_line(f"YOU: {prompt}")
            if _is_stop_command(prompt, stop_words):
                break
            if is_voice_layer_enabled(config):
                wake_word = str(config.get("voice", {}).get("wake_word", "")).strip()
                if wake_word:
                    woke, cmd_text = extract_wake_command(prompt, wake_word)
                    if not woke or not cmd_text:
                        continue
                    prompt = cmd_text
            res = answer_query(
                prompt,
                config,
                speak=speak,
                play=play,
                language=language or stt.get("language"),
                brain=client,
                subprocess_run=subprocess_run,
            )
            turns.append(res)
            write_line(f"JARVIS ({res['source']}): {res['reply']}")
        return turns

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


def run_selftest(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate voice configuration and free STT/TTS readiness without requiring a microphone."""
    try:
        config = cfg if cfg is not None else load_config()
    except Exception as exc:
        return {"ok": False, "mic_required": False, "error": f"config load failed: {redact_text(str(exc))}"}

    if not isinstance(config, dict):
        return {"ok": False, "mic_required": False, "error": "config must be a JSON object"}
    voice_cfg = config.get("voice")
    if not isinstance(voice_cfg, dict):
        return {"ok": False, "mic_required": False, "error": "missing 'voice' section in config"}
    if not isinstance(config.get("paths"), dict):
        return {"ok": False, "mic_required": False, "error": "missing 'paths' section in config"}

    tts_engine = str(voice_cfg.get("tts_engine", "kokoro")).strip().lower()
    if tts_engine not in ("kokoro", "piper", "egtts"):
        return {"ok": False, "mic_required": False, "error": f"unsupported tts_engine: {tts_engine}"}

    try:
        caps = probe_voice_capabilities(config)
        from jarvis.arabic_text import prepare as arabic_prepare
        from jarvis.asr_groq import load_vocab
        from jarvis.voice_router import load_voice_manifest

        if arabic_prepare("جارفيس") != "Jarvis":
            return {"ok": False, "mic_required": False, "error": "arabic_text.prepare sanity check failed"}
        manifest = load_voice_manifest(cfg=config)
        if not isinstance(manifest, dict):
            return {"ok": False, "mic_required": False, "error": "voice manifest did not return a dict"}
        vocab = load_vocab(config)
        if not isinstance(vocab, str) or not vocab.strip():
            return {"ok": False, "mic_required": False, "error": "asr_groq.load_vocab returned empty prompt"}
    except Exception as exc:
        return {"ok": False, "mic_required": False, "error": redact_text(str(exc))}

    return {
        "ok": True,
        "mic_required": False,
        "voice_enabled": is_voice_layer_enabled(config),
        "stt_provider": str(voice_cfg.get("stt_provider", "groq")),
        "groq_stt_model": str(voice_cfg.get("groq_stt_model", "whisper-large-v3")),
        "tts_engine": tts_engine,
        "capabilities": caps,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Voice-First & Text Assistant CLI")
    parser.add_argument("--probe", action="store_true", help="Inspect STT, Kokoro/Piper TTS, mic, and playback support")
    parser.add_argument("--selftest", action="store_true", help="Load config and validate voice layer without requiring a microphone")
    parser.add_argument("--text", type=str, help="Ask Jarvis once via text (optionally speaks reply aloud)")
    parser.add_argument("--loop", action="store_true", help="Read lines in a loop, answer via Groq, speak reply until 'stop'")
    parser.add_argument("--voice", action="store_true", help="Continuous microphone loop (arecord -> STT -> brain -> TTS until 'stop')")
    parser.add_argument("--chat", action="store_true", help="Alias for interactive --loop mode")
    parser.add_argument("--audio", type=Path, help="Transcribe a WAV file and answer via voice/text")
    parser.add_argument("--ptt", action="store_true", help="Push-to-talk microphone mode (falls back cleanly to text)")
    parser.add_argument("--seconds", type=int, default=0, help="Fixed recording length in seconds for --ptt (0=Enter to stop)")
    parser.add_argument("--lang", type=str, choices=("en", "ar", "auto"), default=None, help="Hint STT/TTS language")
    parser.add_argument("--no-speak", action="store_true", help="Skip TTS synthesis")
    parser.add_argument("--no-play", action="store_true", help="Skip speaker playback after synthesizing WAV")
    args = parser.parse_args(argv)

    if args.selftest:
        res = run_selftest()
        if res.get("ok"):
            print(
                f"OK (voice_enabled={res['voice_enabled']}, mic_required=False, "
                f"stt={res['stt_provider']}:{res['groq_stt_model']}, tts={res['tts_engine']})"
            )
            return 0
        print(f"FAILED: {res.get('error', 'unknown selftest error')}")
        return 1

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

        if args.voice or args.loop or args.chat or (not args.text and not args.audio):
            run_voice_loop(cfg, voice=args.voice, speak=speak, play=play, language=args.lang)
            return 0

    except (KillSwitchActiveError, LowMemoryError) as exc:
        print(f"HALTED: {exc}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

def verify_model_sidecar_sha256(model_path: Path) -> bool:
    sidecar = model_path.with_name(model_path.name + ".sha256")
    if not sidecar.is_file() or not model_path.is_file():
        return True
    import hashlib
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    h = hashlib.sha256()
    with model_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    if h.hexdigest().lower() != expected:
        raise ValueError(f"SHA-256 mismatch for {model_path.name}")
    return True

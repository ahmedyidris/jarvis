import functools
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from jarvis.config import get_user_home

try:
    import requests
except ImportError:
    requests = None

API = "https://api.groq.com/openai/v1/audio/transcriptions"
VOCAB = "Hi, my name is Ahmed Yasin Idris. I am from Egypt. I studied mechanical engineering. Prompt engineering, portfolio, resume, AI, Jarvis."
_UNSET = object()
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_SECRET_SUB_RE = re.compile(r"gsk_[A-Za-z0-9_-]{8,}")

_LANG_MAP = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "ar": "ar",
    "ara": "ar",
    "arabic": "ar",
}


def _scrub(text: Any) -> str:
    return _SECRET_SUB_RE.sub("[REDACTED]", str(text or ""))


def normalize_language(language: Any) -> str | None:
    """Normalize a language tag to ISO-639-1 ('en', 'ar', ...) or None for auto-detection."""
    if language is None:
        return None
    clean = str(language).strip().lower().replace("_", "-")
    if not clean or clean in ("auto", "detect", "none", "null"):
        return None
    if clean in _LANG_MAP:
        return _LANG_MAP[clean]
    base = clean.split("-", 1)[0]
    if base in _LANG_MAP:
        return _LANG_MAP[base]
    return base if re.fullmatch(r"[a-z]{2,3}", base) else None


def resolve_asr_language(
    cfg: dict[str, Any] | None = None,
    *,
    scope: str = "clips",
    language: Any = _UNSET,
) -> str | None:
    """Resolve ASR language from explicit override or config without hardcoding English."""
    if language is not _UNSET:
        return normalize_language(language)
    if not isinstance(cfg, dict):
        return None
    clips_cfg = cfg.get("clips") if isinstance(cfg.get("clips"), dict) else {}
    voice_cfg = cfg.get("voice") if isinstance(cfg.get("voice"), dict) else {}
    if scope == "voice":
        for raw in (voice_cfg.get("stt_language"), voice_cfg.get("language"), cfg.get("stt_language")):
            if raw is not None and str(raw).strip() != "":
                return normalize_language(raw)
        return None
    for raw in (
        clips_cfg.get("asr_language"),
        clips_cfg.get("expected_language"),
        cfg.get("asr_language"),
        voice_cfg.get("stt_language"),
    ):
        if raw is not None and str(raw).strip() != "":
            return normalize_language(raw)
    return None


def _key(cfg=None):
    k = (os.environ.get("GROQ_API_KEY") or "").strip()
    if k:
        return k
    user_home = get_user_home()
    candidates = [
        user_home / "jarvis" / n
        for n in [".env", ".env.local", "config.yaml", "config.yml", "config.json"]
    ]
    if isinstance(cfg, dict):
        env_cfg = (cfg.get("_resolved_paths") or {}).get("env_file") or (cfg.get("paths") or {}).get("env_file")
        if env_cfg:
            candidates.append(Path(str(env_cfg)).expanduser())
    candidates.append(user_home / ".config" / "jarvis" / ".env")
    for p in candidates:
        if p.is_file():
            m = re.search(r"gsk_[A-Za-z0-9_-]{20,}", p.read_text(errors="ignore"))
            if m:
                return m.group(0)
    return ""


def load_vocab(cfg=None, vocab_path=None, *, language: str | None = None):
    """Resolve Groq Whisper vocabulary prompt from config, asr_vocab*.txt, or VOCAB default."""
    if vocab_path is not None:
        p = Path(vocab_path).expanduser()
        if p.is_file():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            if lines:
                return " ".join(lines)
        return VOCAB

    clips_cfg = cfg.get("clips") if isinstance(cfg, dict) and isinstance(cfg.get("clips"), dict) else {}
    voice_cfg = cfg.get("voice") if isinstance(cfg, dict) and isinstance(cfg.get("voice"), dict) else {}
    lang_norm = normalize_language(language)

    if lang_norm == "ar":
        for key in ("asr_vocab_ar", "groq_vocab_ar"):
            val = clips_cfg.get(key) or voice_cfg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        ar_candidates = []
        if isinstance(cfg, dict):
            paths_cfg = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
            resolved_cfg = cfg.get("_resolved_paths") if isinstance(cfg.get("_resolved_paths"), dict) else {}
            jarvis_home = resolved_cfg.get("jarvis_home") or paths_cfg.get("jarvis_home")
            base_home = Path(str(jarvis_home)).expanduser() if jarvis_home else (get_user_home() / "jarvis")
            ar_candidates.append(base_home / "asr_vocab_ar.txt")
        else:
            ar_candidates.append(get_user_home() / "jarvis" / "asr_vocab_ar.txt")
        for ap in ar_candidates:
            if ap.is_file():
                lines = [ln.strip() for ln in ap.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
                if lines:
                    return " ".join(lines)
        return ""

    for key in ("asr_vocab", "groq_vocab"):
        val = clips_cfg.get(key) or voice_cfg.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(cfg, dict):
        top_val = cfg.get("asr_vocab")
        if isinstance(top_val, str) and top_val.strip():
            return top_val.strip()

    candidates = []
    if isinstance(cfg, dict):
        paths_cfg = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
        resolved_cfg = cfg.get("_resolved_paths") if isinstance(cfg.get("_resolved_paths"), dict) else {}
        jarvis_home = resolved_cfg.get("jarvis_home") or paths_cfg.get("jarvis_home")
        user_home = get_user_home()
        base_home = Path(str(jarvis_home)).expanduser() if jarvis_home else (user_home / "jarvis")
        if lang_norm == "ar":
            candidates.append(base_home / "asr_vocab_ar.txt")
        vocab_file = clips_cfg.get("asr_vocab_file") or paths_cfg.get("asr_vocab_file")
        if vocab_file:
            candidates.append(Path(str(vocab_file)).expanduser())
        candidates.append(base_home / "asr_vocab.txt")
    else:
        user_home = get_user_home()
        if lang_norm == "ar":
            candidates.append(user_home / "jarvis" / "asr_vocab_ar.txt")
        candidates.append(user_home / "jarvis" / "asr_vocab.txt")

    for p in candidates:
        if p.is_file():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            if lines:
                return " ".join(lines)
    return VOCAB


def transcribe_groq(
    path,
    cfg=None,
    log=None,
    language: Any = _UNSET,
    prompt=None,
    model="whisper-large-v3",
    meta_out=None,
    *,
    scope: str = "clips",
):
    if requests is None:
        raise RuntimeError("requests package is not installed")
    k = _key(cfg)
    if not k:
        raise RuntimeError("no GROQ_API_KEY")

    resolved_lang = resolve_asr_language(cfg, scope=scope, language=language)
    if prompt is None:
        if scope == "voice" and resolved_lang != "en":
            prompt = load_vocab(cfg, language="ar") if resolved_lang == "ar" else ""
        else:
            prompt = load_vocab(cfg, language=resolved_lang)

    d = tempfile.mkdtemp()
    try:
        a = d + "/a.flac"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-c:a", "flac", a], check=True, capture_output=True)
        if Path(a).stat().st_size > 24_000_000:
            raise RuntimeError("audio over 24MB limit")
        form_data = [
            ("model", model),
            ("response_format", "verbose_json"),
            ("temperature", "0"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ]
        if prompt:
            form_data.append(("prompt", prompt))
        if resolved_lang:
            form_data.append(("language", resolved_lang))
        with open(a, "rb") as f:
            r = requests.post(
                API,
                headers={"Authorization": "Bearer " + k},
                files={"file": ("a.flac", f, "audio/flac")},
                data=form_data,
                timeout=180,
            )
        r.raise_for_status()
        j = r.json()
        raw_text = str(j.get("text") or "").strip()
        detected_lang = normalize_language(j.get("language")) or resolved_lang
        if detected_lang is None and _ARABIC_CHAR_RE.search(raw_text):
            detected_lang = "ar"
        if isinstance(meta_out, dict):
            meta_out["language"] = detected_lang or "en"
            meta_out["text"] = raw_text
        words = []
        for w in j.get("words") or []:
            tok = str(w.get("word", "")).strip()
            if tok and w.get("start") is not None and w.get("end") is not None:
                words.append({"word": tok, "start": float(w["start"]), "end": float(w["end"])})
        segs = []
        for s in j.get("segments") or []:
            st, en = float(s["start"]), float(s["end"])
            txt = str(s.get("text", "")).strip()
            if txt:
                segs.append({"start": st, "end": en, "text": txt})
        if segs and words:
            buckets = [[] for _ in segs]
            for w in words:
                mid = (w["start"] + w["end"]) * 0.5
                best_idx = min(
                    range(len(segs)),
                    key=lambda idx: (
                        0.0 if segs[idx]["start"] <= mid < segs[idx]["end"]
                        else min(abs(mid - segs[idx]["start"]), abs(mid - segs[idx]["end"])),
                        idx,
                    ),
                )
                buckets[best_idx].append(w)
            for e, ws in zip(segs, buckets):
                if ws:
                    e["words"] = ws
        elif not segs and words:
            segs = [{"start": words[0]["start"], "end": words[-1]["end"], "text": " ".join(w["word"] for w in words), "words": words}]
        return segs, model
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _infer_segment_language(segs: list[dict[str, Any]], groq_meta: dict[str, Any], cfg_lang: str | None) -> str:
    raw = normalize_language(groq_meta.get("language"))
    if raw:
        return raw
    joined = " ".join(str(s.get("text") or "") for s in segs)
    if _ARABIC_CHAR_RE.search(joined):
        return "ar"
    return cfg_lang or "en"


def wrap(orig):
    @functools.wraps(orig)
    def transcribe_video(video_path, cfg, logger, *, has_audio=True, meta_out=None):
        if has_audio:
            try:
                cfg_lang = resolve_asr_language(cfg, scope="clips")
                groq_meta: dict[str, Any] = {}
                try:
                    segs, model = transcribe_groq(
                        video_path,
                        cfg,
                        logger,
                        language=cfg_lang,
                        meta_out=groq_meta,
                        scope="clips",
                    )
                except TypeError:
                    # Compatibility with tests mocking transcribe_groq with a 3-arg fake
                    segs, model = transcribe_groq(video_path, cfg, logger)
                if segs:
                    wc = sum(len(s.get("words") or []) for s in segs)
                    detected_lang = _infer_segment_language(segs, groq_meta, cfg_lang)
                    if meta_out is not None:
                        meta_out.update(
                            {
                                "gate": "passed",
                                "failed": False,
                                "skipped": False,
                                "detected_language": detected_lang,
                                "language_probability": 1.0,
                                "word_count": wc,
                            }
                        )
                    if logger:
                        logger.info(
                            "Transcribed %s via groq (%s, lang=%s): %d segments, %d words",
                            Path(video_path).name,
                            model,
                            detected_lang,
                            len(segs),
                            wc,
                        )
                    return segs, model
                if logger:
                    logger.warning("Groq returned no segments for %s; using local", Path(video_path).name)
            except Exception as exc:
                if logger:
                    logger.warning("Groq failed (%s); using local", _scrub(exc))
        return orig(video_path, cfg, logger, has_audio=has_audio, meta_out=meta_out)
    return transcribe_video

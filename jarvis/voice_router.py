"""Manifest + route-table voice selector ported from jarvis-x code/voice-router.js."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from jarvis.config import get_path, load_config

# Exact route table and unsupported notes preserved from ~/jarvis-x/code/voice-router.js.
ROUTES: dict[str, dict[str, str]] = {
    "en": {"engine": "piper", "voice": "en_US-amy-medium"},
    "en-us": {"engine": "piper", "voice": "en_US-amy-medium"},
    "en-gb": {"engine": "piper", "voice": "en_GB-alba-medium"},
    "ar": {"engine": "piper", "voice": "ar_JO-kareem-medium"},
    "ar-jo": {"engine": "piper", "voice": "ar_JO-kareem-medium"},
    "ar-gulf": {"engine": "piper", "voice": "ar-AE-emirati-female"},
    "ar-ae": {"engine": "piper", "voice": "ar-AE-emirati-female"},
}

UNSUPPORTED: dict[str, str] = {
    "en-au": (
        "No Australian voice installed. Kokoro would have covered it but its import fails here; "
        "a Piper en_AU voice would need downloading and a ROUTES entry."
    ),
    "ar-eg": (
        "Egyptian Arabic has no CPU-viable local model yet -- Habibi-TTS/NAMAA were both ruled out "
        "(diffusion architecture too slow, or too large for this machine's disk). Use ar-gulf or ar-jo for now."
    ),
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "en": "english",
    "eng": "english",
    "english": "english",
    "ar": "arabic",
    "ara": "arabic",
    "arabic": "arabic",
}

_ACCENT_ALIASES: dict[str, dict[str, str]] = {
    "english": {
        "us": "us",
        "usa": "us",
        "american": "us",
        "en-us": "us",
        "uk": "uk",
        "gb": "uk",
        "british": "uk",
        "en-gb": "uk",
        "au": "au",
        "aus": "au",
        "australian": "au",
        "en-au": "au",
        "in": "in",
        "ind": "in",
        "indian": "in",
        "en-in": "in",
    },
    "arabic": {
        "fusha": "fusha",
        "msa": "fusha",
        "jo": "fusha",
        "ar-jo": "fusha",
        "jordanian": "fusha",
        "eg": "egyptian",
        "egy": "egyptian",
        "egyptian": "egyptian",
        "ar-eg": "egyptian",
        "gulf": "gulf",
        "ae": "gulf",
        "khaleeji": "gulf",
        "emirati": "gulf",
        "ar-gulf": "gulf",
        "ar-ae": "gulf",
        "lev": "levantine",
        "levantine": "levantine",
        "mor": "moroccan",
        "ma": "moroccan",
        "moroccan": "moroccan",
    },
}


def resolve_manifest_path(
    manifest_path: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve ~/jarvis/config/voice-manifest.json path inside jarvis_home."""
    if manifest_path is not None:
        return Path(manifest_path).expanduser()
    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    configured = voice_cfg.get("voice_manifest")
    if configured:
        expanded = Path(os.path.expanduser(str(configured)))
        if expanded.is_absolute():
            return expanded
        return get_path(config, "jarvis_home") / expanded
    return get_path(config, "jarvis_home") / "config" / "voice-manifest.json"


def load_voice_manifest(
    manifest_path: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load voice-manifest.json cleanly, returning empty structure if absent or malformed."""
    path = resolve_manifest_path(manifest_path, cfg=cfg)
    if not path.is_file():
        return {"engines": {}, "voices": {}}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {"engines": {}, "voices": {}}
    except (OSError, json.JSONDecodeError):
        return {"engines": {}, "voices": {}}


def _default_route(language: str | None = None, *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return Jarvis's current default TTS choice without changing default behavior."""
    config = cfg or load_config()
    voice_cfg = config.get("voice", {})
    lang_norm = (language or "").strip().lower().replace("_", "-")
    if lang_norm == "ar" or lang_norm == "arabic" or lang_norm.startswith("ar-"):
        return {
            "engine": "piper",
            "voice": str(voice_cfg.get("piper_arabic_voice", "ar_JO-kareem-medium")),
            "language": lang_norm or "ar",
            "accent": None,
            "gender": None,
            "matched": False,
            "source": "default",
        }
    return {
        "engine": str(voice_cfg.get("tts_engine", "kokoro")),
        "voice": str(voice_cfg.get("kokoro_voice", "af_heart")),
        "fallback_voice": str(voice_cfg.get("piper_voice", "en_US-amy-medium")),
        "language": lang_norm or "en",
        "accent": None,
        "gender": None,
        "matched": False,
        "source": "default",
    }


def _parse_lang_accent(language: str | None, accent: str | None) -> tuple[str | None, str | None, str | None]:
    raw_lang = (language or "").strip().lower().replace("_", "-")
    raw_accent = (accent or "").strip().lower().replace("_", "-")
    tag = raw_lang if ("-" in raw_lang or raw_lang in ROUTES or raw_lang in UNSUPPORTED) else None

    base_lang = raw_lang.split("-", 1)[0] if raw_lang else ""
    lang_group = _LANGUAGE_ALIASES.get(raw_lang) or _LANGUAGE_ALIASES.get(base_lang)

    if not raw_accent and "-" in raw_lang:
        raw_accent = raw_lang.split("-", 1)[1]

    if not lang_group and raw_accent:
        for candidate_lang, table in _ACCENT_ALIASES.items():
            if raw_accent in table:
                lang_group = candidate_lang
                break

    norm_accent = _ACCENT_ALIASES.get(lang_group or "", {}).get(raw_accent, raw_accent or None)
    return lang_group, norm_accent, tag


def _pick_manifest_candidate(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not entries:
        return None
    for entry in entries:
        if entry.get("primary"):
            return entry
    return entries[0]


def resolve_route(
    lang_accent: str,
    *,
    strict: bool = False,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct equivalent of voice-router.js resolveRoute(langAccent)."""
    key = (lang_accent or "").strip().lower().replace("_", "-")
    if key in UNSUPPORTED:
        if strict:
            raise ValueError(UNSUPPORTED[key])
        route = _default_route(key, cfg=cfg)
        route["unsupported_reason"] = UNSUPPORTED[key]
        return route
    if key in ROUTES:
        entry = ROUTES[key]
        return {
            "engine": entry["engine"],
            "voice": entry["voice"],
            "language": key,
            "accent": key.split("-", 1)[1] if "-" in key else None,
            "gender": None,
            "matched": True,
            "source": "routes",
        }
    if strict:
        known = ", ".join(sorted(ROUTES.keys()))
        raise ValueError(f'No route for "{lang_accent}". Known: {known}')
    return _default_route(key, cfg=cfg)


def resolve_voice(
    language: str | None = None,
    accent: str | None = None,
    gender: str | None = None,
    *,
    manifest: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pick engine and voice from manifest + routes; fall back to Jarvis default if unmatched."""
    config = cfg or load_config()
    manifest_data = manifest if manifest is not None else load_voice_manifest(cfg=config)
    lang_group, norm_accent, compound_tag = _parse_lang_accent(language, accent)
    norm_gender = (gender or "").strip().lower() or None

    # Exact gender-unspecified compound tag check against verified voice-router.js ROUTES first.
    if norm_gender is None and compound_tag and compound_tag in ROUTES:
        return resolve_route(compound_tag, strict=False, cfg=config)

    if lang_group and norm_accent:
        voices_tree = manifest_data.get("voices", {})
        accent_block = voices_tree.get(lang_group, {}).get(norm_accent)
        if isinstance(accent_block, dict):
            if norm_gender:
                candidates = accent_block.get(norm_gender, [])
                if isinstance(candidates, list):
                    chosen = _pick_manifest_candidate(candidates)
                    if chosen:
                        return {
                            "engine": chosen.get("engine", "piper"),
                            "voice": chosen["id"],
                            "language": lang_group,
                            "accent": norm_accent,
                            "gender": norm_gender,
                            "quality": chosen.get("quality"),
                            "matched": True,
                            "source": "voice-manifest",
                        }
                # Specific requested gender does not exist under this accent -> default fallback.
                return _default_route(language, cfg=config)

            for g_name in ("female", "male"):
                candidates = accent_block.get(g_name, [])
                if isinstance(candidates, list):
                    chosen = _pick_manifest_candidate(candidates)
                    if chosen:
                        return {
                            "engine": chosen.get("engine", "piper"),
                            "voice": chosen["id"],
                            "language": lang_group,
                            "accent": norm_accent,
                            "gender": g_name,
                            "quality": chosen.get("quality"),
                            "matched": True,
                            "source": "voice-manifest",
                        }

    if compound_tag and compound_tag in ROUTES and norm_gender is None:
        return resolve_route(compound_tag, strict=False, cfg=config)

    return _default_route(language, cfg=config)

"""Arabic & bilingual TTS text normalization."""

from __future__ import annotations

import re

LATIN_NAMES: dict[str, str] = {
    "جارفيس إكس": "Jarvis X",
    "جيرس ناكس": "Jarvis X",
    "جارفيس": "Jarvis",
    "\u062c\u0627\u0631\u0641\u064a\u0633": "Jarvis",
    "جارفس": "Jarvis",
    "جيرفس": "Jarvis",
    "جيرفيس": "Jarvis",
    "چارفيس": "Jarvis",
    "أحمد ياسين إدريس": "Ahmed Yasin Idris",
    "أحمد إدريس": "Ahmed Idris",
    "جوجل": "Google",
    "جيميل": "Gmail",
    "يوتيوب": "YouTube",
    "واتساب": "WhatsApp",
    "أندرويد": "Android",
    "ويندوز": "Windows",
    "لينكس": "Linux",
    "كروم": "Chrome",
    "بايثون": "Python",
    "دوكر": "Docker",
    "جيت هاب": "GitHub",
}

_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF\uFE0F]")
_TATWEEL_RE = re.compile(r"\u0640+")
_MARKDOWN_RE = re.compile(r"[*`#_~]+")


def prepare(text: str) -> str:
    """Normalize names, strip emojis/markdown/tatweel, and keep spacing clean before Arabic TTS."""
    out = text or ""
    for ar, latin in LATIN_NAMES.items():
        out = out.replace(ar, latin)
    out = _EMOJI_RE.sub("", out)
    out = _TATWEEL_RE.sub("", out)
    out = _MARKDOWN_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip()

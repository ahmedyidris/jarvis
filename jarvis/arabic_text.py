"""Arabic TTS text prep ported from jarvis-x code/arabic_text.py."""

from __future__ import annotations

import re

LATIN_NAMES: dict[str, str] = {
    "جارفيس إكس": "Jarvis X",
    "جيرس ناكس": "Jarvis X",
    "جارفيس": "Jarvis",
    "\u062c\u0430\u0440\u0432\u0438\u0441": "Jarvis",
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


def prepare(text: str) -> str:
    """Restore Latin spellings for brand/proper names and strip emojis before Arabic TTS."""
    out = text or ""
    for ar, latin in LATIN_NAMES.items():
        out = out.replace(ar, latin)
    out = _EMOJI_RE.sub("", out)
    return re.sub(r"\s+", " ", out).strip()

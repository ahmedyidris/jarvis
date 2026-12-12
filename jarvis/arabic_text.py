"""Arabic & bilingual TTS text normalization and segmentation."""
from __future__ import annotations
import re

LATIN_NAMES: dict[str, str] = {
    "جارفيس": "Jarvis",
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
_AR_RE = re.compile(r"[\u0600-\u06FF]")
_LAT_RE = re.compile(r"[A-Za-z]{2,}")

def contains_arabic(text: str) -> bool:
    return bool(_AR_RE.search(text or ""))

def contains_latin(text: str) -> bool:
    return bool(_LAT_RE.search(text or ""))

def is_bilingual_text(text: str) -> bool:
    return contains_arabic(text) and len(_LAT_RE.findall(text or "")) >= 2

def prepare(text: str) -> str:
    out = text or ""
    for ar, latin in LATIN_NAMES.items():
        out = out.replace(ar, latin)
    out = _MARKDOWN_RE.sub(" ", _TATWEEL_RE.sub("", _EMOJI_RE.sub("", out)))
    return re.sub(r"\s+", " ", out).strip()

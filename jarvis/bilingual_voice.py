"""Bilingual EN+AR sentence/clause splitting and sample-rate-matched WAV stitching."""
from __future__ import annotations
from array import array
from pathlib import Path
import re
import wave
from jarvis.arabic_text import contains_arabic, contains_latin

_SENT_RE = re.compile(r"(?<=[.!؟?\n])\s+")
_PHRASE_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9_./:-]*(?:\s+[A-Za-z0-9][A-Za-z0-9_./:-]*)+[.!?]?)")
_LAT_W = re.compile(r"[A-Za-z]{2,}")

def split_bilingual_segments(text: str) -> list[tuple[str, str]]:
    raw = re.sub(r"\s+", " ", (text or "")).strip()
    if not raw:
        return []
    if contains_arabic(raw) and not contains_latin(raw):
        return [("ar", raw)]
    if not contains_arabic(raw):
        return [("en", raw)]
    parts: list[tuple[str, str]] = []
    for sent in [s.strip() for s in _SENT_RE.split(raw) if s.strip()]:
        if contains_arabic(sent) and not contains_latin(sent):
            parts.append(("ar", sent))
        elif contains_latin(sent) and not contains_arabic(sent):
            parts.append(("en", sent))
        else:
            cur, hit = 0, False
            for m in _PHRASE_RE.finditer(sent):
                ph = m.group(1).strip()
                if len(_LAT_W.findall(ph)) < 2:
                    continue
                hit = True
                pre = sent[cur:m.start()].strip()
                if pre:
                    parts.append(("ar" if contains_arabic(pre) else "en", pre))
                parts.append(("en", ph))
                cur = m.end()
            tail = sent[cur:].strip()
            if tail:
                parts.append(("ar" if contains_arabic(tail) else "en", tail))
            elif not hit:
                parts.append(("ar", sent))
    merged: list[tuple[str, str]] = []
    for lang, chk in parts:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, f"{merged[-1][1]} {chk}")
        else:
            merged.append((lang, chk))
    return merged

def _resample(pcm: array, src_r: int, dst_r: int) -> array:
    if src_r <= 0 or dst_r <= 0 or src_r == dst_r or len(pcm) <= 1:
        return pcm
    n = max(1, int(round(len(pcm) * (dst_r / float(src_r)))))
    if n == 1:
        return array("h", [pcm[0]])
    out, sc, mx = array("h", [0] * n), (len(pcm) - 1) / float(n - 1), len(pcm) - 1
    for i in range(n):
        pos = i * sc
        idx = int(pos)
        out[i] = pcm[mx] if idx >= mx else int(round(pcm[idx] + (pcm[idx + 1] - pcm[idx]) * (pos - idx)))
    return out

def stitch_wav_files(paths: list[Path], out_wav: Path, pause_ms: int = 120) -> bool:
    tracks = []
    for p in paths:
        if p.is_file() and p.stat().st_size > 44:
            with wave.open(str(p), "rb") as wf:
                ch, rate, raw = wf.getnchannels(), wf.getframerate(), wf.readframes(wf.getnframes())
            pcm = array("h")
            pcm.frombytes(raw)
            if ch > 1:
                pcm = array("h", [int(sum(pcm[i * ch:(i + 1) * ch]) // ch) for i in range(len(pcm) // ch)])
            tracks.append((pcm, rate))
    if not tracks:
        return False
    tr = max(r for _, r in tracks)
    pause, merged = array("h", [0] * int(round(tr * (pause_ms / 1000.0)))), array("h")
    for idx, (pcm, rate) in enumerate(tracks):
        if idx > 0 and len(pause):
            merged.extend(pause)
        merged.extend(_resample(pcm, rate, tr))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(tr); wf.writeframes(merged.tobytes())
    return out_wav.is_file() and out_wav.stat().st_size > 44

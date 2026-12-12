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

def synthesize_bilingual(text: str, out_wav: Path, cfg: dict, synth_fn, *, subprocess_run=None) -> dict | None:
    import shutil, tempfile
    from jarvis.arabic_text import is_bilingual_text
    segs = split_bilingual_segments(text) if is_bilingual_text(text) else []
    if len(segs) < 2:
        return None
    td = Path(tempfile.mkdtemp(prefix="jbi_"))
    try:
        pts, engs = [], []
        sc = {**cfg, "voice": {**(cfg.get("voice") or {}), "bilingual_stitch": False}}
        for i, (sl, st) in enumerate(segs):
            r = synth_fn(st, td / f"p{i}.wav", sc, language=sl, subprocess_run=subprocess_run)
            if r.get("ok") and r.get("wav_path"):
                pts.append(Path(r["wav_path"]))
                if r.get("engine") and r["engine"] not in engs:
                    engs.append(str(r["engine"]))
        if pts and stitch_wav_files(pts, out_wav):
            return {"ok": True, "engine": "+".join(engs) or "bilingual", "voice": "bilingual", "wav_path": str(out_wav), "bilingual": True}
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return None

def transcribe_b64_payload(body: dict, cfg: dict) -> tuple[int, dict]:
    import base64
    from jarvis.safety import KillSwitchActiveError, redact_text
    from jarvis.voice import transcribe_audio
    b64 = str(body.get("audio_b64") or "").strip()
    if not b64 or len(b64) > 2_800_000:
        return 400, {"ok": False, "error": "Invalid audio payload."}
    try:
        raw = base64.b64decode(b64, validate=True)
        rl = str(body.get("language") or "").strip().lower()
        stt = transcribe_audio(raw, cfg=cfg, language=None if rl in ("", "auto") else rl)
        return (200 if stt.get("ok") else 422), stt
    except KillSwitchActiveError as exc:
        return 409, {"ok": False, "status": "stopped", "error": redact_text(str(exc))}
    except Exception as exc:
        return 400, {"ok": False, "error": redact_text(str(exc))}

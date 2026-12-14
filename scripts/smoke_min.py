#!/usr/bin/env python3
"""Minimal Jarvis smoke test - read-only state, one Arabic voice call."""
import base64, io, json, os, re, subprocess, sys, time, urllib.error, urllib.request, wave
from pathlib import Path

ROOT = Path.home() / "jarvis"
BASE = "http://127.0.0.1:8765"
PY = str(Path.home() / "venv-ai" / "bin" / "python3")
ok = fail = 0

def rec(level, name, detail=""):
    global ok, fail
    if level == "PASS": ok += 1
    elif level == "FAIL": fail += 1
    print(f"{level:4}  {name}" + (f"  -- {detail}" if detail else ""), flush=True)

def sh(cmd, timeout=900):
    p = subprocess.run(cmd, shell=True, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

def token():
    ef = Path.home() / ".config" / "jarvis" / ".env"
    if not ef.is_file():
        return None
    for line in ef.read_text().splitlines():
        if line.startswith("JARVIS_DASHBOARD_TOKEN="):
            return line.split("=", 1)[1].strip()
    return None

def http(method, path, tok=None, body=None, timeout=30):
    h = {"Content-Type": "application/json"}
    if tok: h["Authorization"] = "Bearer " + tok
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
    except Exception as e: return 0, str(e).encode()

print("\n== GIT ==")
_, out = sh("git log -1 --oneline")
rec("INFO", "HEAD", out.strip())
_, out = sh("git status --porcelain | wc -l")
rec("PASS" if out.strip() == "0" else "WARN", "clean tree", f"{out.strip()} changed")

print("\n== TESTS ==")
_, out = sh(f"PYTHONPATH=. {PY} -m pytest -q 2>&1 | tail -2")
last = out.strip().splitlines()[-1] if out.strip() else "no output"
rec("PASS" if ("passed" in last and "failed" not in last) else "FAIL", "pytest", last)

print("\n== SERVICES ==")
_, out = sh("ss -ltn 2>/dev/null")
for port, label in ((8765, "dashboard"), (8001, "chatterbox")):
    rec("PASS" if re.search(rf":{port}\s", out) else "FAIL", f"{label} on {port}")

print("\n== STATIC ROUTES ==")
for path in ("/", "/companion", "/manifest.webmanifest", "/sw.js", "/icon-192.png"):
    s, _ = http("GET", path)
    rec("PASS" if s == 200 else "FAIL", f"GET {path}", f"HTTP {s}")

print("\n== AUTH ==")
tok = token()
if tok:
    s, _ = http("GET", "/api/status", tok)
    rec("PASS" if s == 200 else "FAIL", "GET /api/status with token", f"HTTP {s}")
    s, _ = http("GET", "/api/status")
    rec("PASS" if s in (401, 403) else "FAIL", "GET without token rejected", f"HTTP {s}")
else:
    rec("FAIL", "token in .env", "not found at ~/.config/jarvis/.env")

print("\n== VOICE AR (uses quota, ~20-60s) ==")
if tok:
    t0 = time.time()
    s, raw = http("POST", "/api/voice/ask", tok,
                  {"text": "قل مرحبا في جملة قصيرة واحدة.", "language": "ar",
                   "speak": True, "voice": "ahmed-clone-ar"}, timeout=300)
    took = time.time() - t0
    try: data = json.loads(raw)
    except Exception: data = {}
    tts = data.get("tts") or {}
    engine = tts.get("engine")
    b64 = data.get("audio_b64") or ""
    secs = None
    if b64:
        wav = base64.b64decode(b64)
        Path("/tmp/jarvis_smoke_ar.wav").write_bytes(wav)
        try:
            with wave.open(io.BytesIO(wav)) as wf:
                secs = wf.getnframes() / wf.getframerate()
        except Exception:
            pass
    rec("PASS" if engine == "chatterbox" and b64 else "WARN",
        "AR voice", f"engine={engine} audio={(f'{secs:.1f}s' if secs else 'none')} took={took:.0f}s")
    if b64:
        print(f"\n  LISTEN: aplay /tmp/jarvis_smoke_ar.wav")

print(f"\n== SUMMARY ==\nPASS={ok}  FAIL={fail}")
sys.exit(1 if fail else 0)

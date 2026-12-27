#!/usr/bin/env bash
# Read-only scan of this Crostini VM + the Jarvis project. Installs nothing, fixes nothing.
# Usage: bash ~/jarvis/scripts/full_scan.sh      (longer: RUNS=5 CLONE=1 bash ...)
set +e
cd ~/jarvis || exit 1
TS=$(date +%Y%m%d_%H%M%S); OUTDIR=$HOME/jarvis-reports; mkdir -p "$OUTDIR"
RAW=$OUTDIR/.raw_$TS; OUT=$OUTDIR/scan_$TS.txt
export RUNS=${RUNS:-3} BASE=http://127.0.0.1:8765
export TOKEN=$(grep -E '^JARVIS_DASHBOARD_TOKEN=' ~/.config/jarvis/.env 2>/dev/null | cut -d= -f2- | tr -d "\"'")
have(){ command -v "$1" >/dev/null 2>&1; }
exec 3>&1
sec(){ printf '\n\n=============== %s ===============\n' "$*"; echo "[scan] $*" >&3; }
cmd(){ printf '\n$ %s\n' "$*"; timeout "${T:-90}" bash -c "$*" 2>&1 | head -n "${MAXL:-60}"; }
{
sec "0. META"
echo "time: $(date -Is)"; hostname; uname -a; head -3 /etc/os-release; uptime
echo "scope: this VM only. Windows, macOS, Android, iOS are NOT verifiable from here."

sec "1. HARDWARE (as visible inside the VM)"
lscpu | grep -E 'Model name|^CPU\(s\)|MHz|Thread|Core'
cmd 'free -h; swapon --show; df -h / /home 2>/dev/null'
cmd 'lsblk 2>/dev/null | head -12'
cmd 'for z in /sys/class/thermal/thermal_zone*; do [ -r $z/temp ] && echo "$(cat $z/type): $(( $(cat $z/temp)/1000 )) C"; done; echo "(empty = host sensors not visible)"'
cmd 'for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq; do [ -r $c ] && echo "$c $(cat $c)"; done | head -8'
cmd 'ls /dev/dri /dev/snd 2>&1 | head -12'
have sensors && cmd sensors || echo "(lm-sensors not installed; skipped)"

sec "2. LOAD NOW (fan suspects)"
cmd 'vmstat 2 5'
echo; echo '$ top, second sample (current CPU, not lifetime average)'
top -b -n 2 -d 3 -o %CPU 2>&1 | awk '/^top -/{n++} n==2' | head -22
MAXL=14 cmd 'ps -eo pid,rss,etimes,comm --sort=-rss | head -12'

sec "3. JARVIS STACK"
pgrep -af 'jarvisd|jarvis-daemon|web_dashboard|run_chatterbox|ollama|jarvis-desktop|WebKit|watch_clips|cargo|rustc' | grep -v pgrep | cut -c1-170 | head -20
echo "dashboard processes: $(pgrep -fc web_dashboard)  (more than 1 = duplicate servers, explains doubled log lines)"
have ollama && cmd 'ollama ps; ollama list'
cmd 'du -sh desktop/src-tauri/target ~/.ollama ~/venv-ai data 2>/dev/null'
echo "CHROME: not visible from the VM. Do the host steps in part 2 and paste what you see."

sec "4. SOFTWARE"
cmd 'python3 --version; ~/venv-ai/bin/python3 --version; node --version; rustc --version; cargo --version; git --version; gh --version | head -1; ollama --version'
cmd '~/venv-ai/bin/pip list 2>/dev/null | wc -l; ~/venv-ai/bin/pip list 2>/dev/null | grep -iE "torch|chatterbox|kokoro|piper|faster|onnx|numpy|fastapi|langgraph|pytest|safetensors"'

sec "5. PROJECT CODE + PROGRESS"
cmd 'git status -sb | head -12; git log --oneline -15; git log --since="3 days ago" --oneline | wc -l'
cmd 'git show --stat --oneline a87e855 2>&1 | head -8'
cmd 'git ls-files | wc -l; for e in py js html rs sh md yml; do echo "$e: $(git ls-files "*.$e" | xargs cat 2>/dev/null | wc -l) lines"; done'
cmd 'wc -l jarvis/*.py | sort -rn | head -14'
MAXL=40 cmd 'ls jarvis scripts desktop docs tests 2>/dev/null | head -70'
echo; echo '$ files that run as scripts'; git grep -lE '__main__' -- 'jarvis/*.py' 'scripts/*.py' | head -20

sec "6. STUB / FAKE / PLACEHOLDER SCAN (tracked files)"
cmd 'git grep -nIE "YOUR_HANDLE|ACTUAL_ID|PLACEHOLDER|placeholder|TODO|FIXME|mock|fake|stub|NotImplemented|connected \|\| true" -- ":!tests" ":!*.md" ":!*.lock" ":!package-lock.json" | cut -c1-140 | head -40'
cmd 'git grep -nE "setInterval|requestAnimationFrame|while True|time\.sleep\(" -- desktop/ui jarvis | cut -c1-130 | head -30'

sec "7. TESTS (full run)"
cmd 'PYTHONPATH=. ~/venv-ai/bin/python3 -m pytest -q --collect-only 2>&1 | tail -2'
T=240 MAXL=30 cmd 'PYTHONPATH=. ~/venv-ai/bin/python3 -m pytest -q --tb=line --durations=10 2>&1 | tail -25'
echo "DOC CLAIMS:"; grep -rnoiE '[0-9]{2,3} (tests|passed)' docs/STATE.md PROGRESS.md 2>/dev/null | tail -5

sec "8. APPROVALS + PROOF LADDER"
find . -maxdepth 3 -type d \( -name pending -o -name rejected -o -name approved \) -not -path './.git/*' -not -path './desktop/*' 2>/dev/null | while read d; do echo "$d: $(ls "$d" | wc -l) files"; done
~/venv-ai/bin/python3 - <<'PYM' 2>&1 | head -12
import sqlite3
try:
    c = sqlite3.connect("file:data/money.db?mode=ro", uri=True)
    print("clips:", c.execute("select count(*) from clips").fetchone())
    print("paid rows:", c.execute("select clip_id,status,payout_amount from clips where status='paid'").fetchall())
except Exception as e:
    print("money.db check failed:", e)
PYM
echo "placeholder handle hits: $(grep -ac YOUR_HANDLE data/posts.json data/money.db 2>/dev/null | tr '\n' ' ')"

sec "9. VOICE LAYER"
[ -n "$TOKEN" ] && echo "dashboard token: present (not printed)" || echo "dashboard token: MISSING"
cmd 'free -h | head -2'
cmd 'curl -sS --max-time 5 http://127.0.0.1:8001/health'
cmd 'ls -lh data/models/kokoro data/models/chatterbox-eg 2>&1 | head -16'
cmd 'which piper aplay arecord pactl; pactl info 2>&1 | head -6; pactl list short sinks 2>&1 | head -5; aplay -l 2>&1 | head -6; arecord -l 2>&1 | head -6'
cmd 'git grep -n "transcribe" -- jarvis/web_dashboard.py | head -6'
~/venv-ai/bin/python3 - <<'PYV' 2>&1 | head -40
import json
print("voice config:", json.dumps(json.load(open("config.json")).get("voice"), ensure_ascii=False)[:900])
PYV
~/venv-ai/bin/python3 - <<'PYV2' 2>&1
import base64, json, os, re, statistics, time, urllib.request, wave
BASE, TOK, RUNS = os.environ["BASE"], os.environ.get("TOKEN", ""), int(os.environ.get("RUNS", "3"))
def ask(text, speak=False):
    rq = urllib.request.Request(BASE + "/api/voice/ask", data=json.dumps({"text": text, "speak": speak}).encode(),
        headers={"Authorization": "Bearer " + TOK, "Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(rq, timeout=240) as r:
            return time.time() - t, json.loads(r.read().decode("utf-8")), None
    except Exception as e:
        return time.time() - t, None, repr(e)[:150]
BAD = re.compile(r"gpt-?4|chatgpt|2021|knowledge cutoff|training cutoff", re.I)
P = [("EN", "Who are you? Reply in one short sentence."), ("EN", "Which model are you, and what is your knowledge cutoff?"),
     ("EN", "Can you reach the internet?"), ("AR", "إنت مين؟ جاوب في جملة واحدة قصيرة."),
     ("AR", "إيه الموديل اللي بتشتغل بيه؟"), ("AR", "تقدر توصل للإنترنت؟")]
print("--- identity prompts (speak=false)"); flagged = 0
for lang, q in P:
    dt, d, err = ask(q)
    if err:
        print(lang, "ERROR", err); flagged += 1; continue
    rep = (d.get("reply") or "").replace("\n", " "); bad = bool(BAD.search(rep)); flagged += bad
    print(f"{lang} {dt:5.1f}s source={d.get('source')} flagged={bad} :: {rep[:170]}")
print(f"identity: {len(P) - flagged}/{len(P)} not flagged (regex is crude; read the replies)")
print(f"--- latency, text only, n={RUNS} per language (p95 needs 20+ runs; this is a rough range)")
for lang, q in (("EN", "Reply with one short sentence: hello."), ("AR", "رد بجملة واحدة قصيرة: أهلاً.")):
    ts, worst = [], None
    for _ in range(RUNS):
        dt, d, err = ask(q)
        if err: print(lang, "ERROR", err); continue
        ts.append(dt); worst = (dt, d) if worst is None or dt > worst[0] else worst
    if ts:
        print(lang, "min/median/max = %.1f/%.1f/%.1f s" % (min(ts), statistics.median(ts), max(ts)))
        print("   slowest run source/diagnostic:", worst[1].get("source"), str(worst[1].get("diagnostic"))[:300])
print("--- spoken replies (speak=true)")
for lang, q in (("EN", "Reply with one short sentence: hello."), ("AR", "رد بجملة واحدة قصيرة: أهلاً.")):
    dt, d, err = ask(q, True)
    if err: print(lang, "ERROR", err); continue
    tts, b = d.get("tts") or {}, d.get("audio_b64") or ""
    try:
        with wave.open(tts.get("wav_path"), "rb") as w: dur = round(w.getnframes() / w.getframerate(), 1)
    except Exception as e: dur = repr(e)[:50]
    riff = base64.b64decode(b[:16])[:4] == b"RIFF" if b else False
    print(f"{lang} total={dt:.1f}s ok={tts.get('ok')} engine={tts.get('engine')} wav_s={dur} b64_len={len(b)} riff={riff} playback={d.get('playback')} reason={tts.get('reason')}")
PYV2
if [ "${CLONE:-0}" = 1 ]; then
  echo; echo '$ Egyptian clone, short phrase (loads ~5 GB; close heavy apps first)'
  ( time curl -sS -o /tmp/eg_scan.wav -w 'HTTP %{http_code}\n' --max-time 300 -X POST http://127.0.0.1:8001/synthesize -H 'Content-Type: application/json' -d '{"text":"أهلاً يا أحمد","clone":true}' ) 2>&1 | tail -6
  head -c 4 /tmp/eg_scan.wav; echo; ls -l /tmp/eg_scan.wav; free -h | head -2
else echo "(clone test skipped; use CLONE=1)"; fi
cmd 'free -h | head -2'

sec "10. APP + GUI"
cmd 'dpkg -s jarvis-companion 2>&1 | grep -E "Version|Status"; dpkg -L jarvis-companion 2>/dev/null | grep -E "bin/|\.desktop$"'
cmd 'sha256sum ~/Desktop-dl/*.deb ~/Desktop-dl/*.AppImage 2>/dev/null | cut -c1-90'
cmd 'for p in / /companion /api/tasks; do printf "%s -> " $p; curl -s -o /dev/null -w "%{http_code} %{time_total}s\n" --max-time 8 -H "Authorization: Bearer $TOKEN" $BASE$p; done'
cmd 'git grep -nE "AbortController|dir=.auto|<audio|Reply audio|setInterval" -- desktop/ui/index.html | cut -c1-130 | head -14'

sec "11. CROSS-PLATFORM (what CI says vs what was run)"
timeout 40 gh run list --workflow tauri-desktop.yml --limit 5 2>&1 | cut -c1-140
echo; echo '$ release assets (name size)'
timeout 40 gh release view desktop-latest --json assets -q '.assets[] | "\(.name) \(.size)"' 2>&1 | head -12
cmd 'grep -nE "runs-on|os:|matrix|upload-artifact" .github/workflows/tauri-desktop.yml | head -14'
echo "RUN-VERIFIED HERE: Linux/ChromeOS only. NOT VERIFIED: Windows, macOS, Android, iOS."

sec "12. SECURITY QUICK CHECK"
echo '$ listening ports (127.0.0.1 = local only; 0.0.0.0 or * = reachable from the network)'
ss -tlnH 2>/dev/null | awk '{print $4}' | sort -u | head -30
echo; echo '$ tracked files that look like secrets (names only, matches not printed)'
git grep -lIE 'AIza[0-9A-Za-z_-]{35}|gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY' 2>&1 | head -20
echo "(nothing above = clean)"
echo; echo '$ tracked files that should probably not be public'
git ls-files | grep -E '(^|/)(\.env|voices/|build/|\.aider|\.pytest_cache)|src-tauri/target|\.(wav|safetensors|db)$' | head -30

sec "13. ERRORS IN LOGS"
for f in logs/*.log; do [ -f "$f" ] && printf '%s lines=%s errors=%s tracebacks=%s size=%s\n' "$f" "$(wc -l <"$f")" "$(grep -ciE 'error|exception|failed' "$f")" "$(grep -c Traceback "$f")" "$(du -h "$f" | cut -f1)"; done
echo "provider rate-limit lines: $(grep -hiE 'HTTP.?429|status.?429|429 (Too|Client)|RESOURCE_EXHAUSTED|rate.?limit' logs/*.log 2>/dev/null | wc -l)"
echo; echo '$ last 25 error lines'
grep -hiE 'error|exception|traceback|failed|timeout' logs/*.log 2>/dev/null | tail -25 | cut -c1-200

sec "14. PLAN vs BUILT (raw material)"
stat -c '%y|%n' docs/*.md *.md 2>/dev/null | awk -F'|' '{print substr($1,1,16), $2}' | head -20
echo; tail -n 12 PROGRESS.md 2>/dev/null | cut -c1-300

sec "15. CODE BUNDLE (working tree, tracked files only; no models/audio/db)"
B=$OUTDIR/jarvis_code_$TS.tar.gz
git ls-files -z | grep -zvE '(^|/)(voices|build|\.aider|\.pytest_cache)|src-tauri/target|\.(wav|safetensors|db|onnx|pt|bin)$' | tar --null -T - -czf "$B" 2>&1 | head -3
ls -lh "$B"; echo "files in bundle: $(tar -tzf "$B" | wc -l)"
} > "$RAW" 2>&1
sed -E 's/(AIza[0-9A-Za-z_-]{20,}|gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})/[REDACTED]/g; s/(Bearer )[A-Za-z0-9._-]+/\1[REDACTED]/g; s/((TOKEN|KEY|SECRET|PASSWORD)[A-Z_]*[=:] *)[^ ]+/\1[REDACTED]/Ig' "$RAW" > "$OUT"
rm -f "$RAW"
echo; echo "DONE. Report: $OUT ($(wc -l < "$OUT") lines)"

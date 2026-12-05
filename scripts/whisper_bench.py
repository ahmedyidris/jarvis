import subprocess, sys, textwrap
CHILD = textwrap.dedent(r"""
import json, os, resource, sys, time
if os.environ.get("CAP"):
    lim = 1536 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
from faster_whisper import WhisperModel
size, path = sys.argv[1], sys.argv[2]
t0 = time.time()
m = WhisperModel(size, device="cpu", compute_type="int8", local_files_only=True)
t1 = time.time()
segs, info = m.transcribe(path, word_timestamps=True)
segs = list(segs)
t2 = time.time()
print(json.dumps({"size": size, "load_s": round(t1-t0, 1),
  "decode_s": round(t2-t1, 1), "audio_s": round(info.duration, 1),
  "rtf": round((t2-t1)/info.duration, 2),
  "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
  "words": sum(len(s.words or []) for s in segs),
  "sample": "".join(s.text for s in segs)[:120]}, ensure_ascii=False))
""")
for size in sys.argv[2:] or ["tiny", "base", "small"]:
    r = subprocess.run([sys.executable, "-c", CHILD, size, sys.argv[1]],
                       capture_output=True, text=True)
    print(r.stdout.strip() or "FAILED %s: %s" % (size, r.stderr.strip()[-300:]))

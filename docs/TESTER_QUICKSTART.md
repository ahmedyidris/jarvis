# Jarvis Diagnostics — External Tester Quickstart

Run system diagnostics, bundle export, and SHA-256 verification locally with zero API keys.

## 1. Fresh Install
```bash
git clone https://github.com/aiwithahmed2025/jarvis.git && cd jarvis
python3 -m venv .venv && .venv/bin/pip install -e .
```

## 2. Scan, Export & Verify
```bash
.venv/bin/jarvis diagnostics
.venv/bin/jarvis bundle --out /tmp/jarvis-diag.zip
.venv/bin/jarvis inspect /tmp/jarvis-diag.zip
```

All secrets, tokens, and home paths are redacted automatically.

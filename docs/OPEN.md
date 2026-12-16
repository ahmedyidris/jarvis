# OPEN Questions & Findings

## 2026-12-16 — CI portability & unproven workflow steps
- Windows-only test assumptions in `tests/test_jarvis_autonomy.py`, `tests/test_jarvis_dashboard.py`, `tests/test_jarvis_enroll.py`, and `tests/test_jarvis_security.py` (POSIX script execution and `0o600`/`0o644` mode checks).
- Unproven CI steps on `ubuntu-latest` to verify locally: `~/venv-ai/bin/python3 -m pip install --no-deps -e .`, console script `--help` checks, `~/venv-ai/bin/python3 -m jarvis.security_audit --json`, and targeted pytest runs.

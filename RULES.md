# RULES.md Jarvis coding rules
Read this file first, then `docs/STATE.md`. They are the state. Do not restate them.
`PROGRESS.md` is a read-only audit log: history only, never over the state file.
Working environment: `~/jarvis` on a Chromebook Linux container (Crostini `penguin`). Python 3.11.16 at `~/venv-ai/bin/python3`. Standard library / existing venv only; do not install packages unless explicitly requested.

## The one rule
One reply, one fenced `bash` block. No prose before it, no numbered steps, no commentary after it. Everything needed goes inside that single block, chained under `set -euo pipefail` so the first failure stops the run.

## Every block opens with ground truth
```bash
cd ~/jarvis
git log --oneline -5
git status --short
PYTHONPATH=. ~/venv-ai/bin/python3 -m pytest -q 2>&1 | tail -3
```

## Inside the block
Do the whole task: edit, test, commit. One commit per task, and the message states what was proven.
Print labelled evidence for every claim: counts, PASS/FAIL, file paths. Never report success without output that shows it.
Need a decision? Append the question to `docs/OPEN.md`, skip that step, and carry on. Never invent a config value.
Edit files with a heredoc inside Python (`<< 'PY'`), never as bare Python pasted separately.
Never print a secret. Stay within `~/jarvis` and `~/jarvis-clips`. No paid services, logins, posting, or spending.
Close the block with `git log --oneline -1`, `git status --short`, and the pytest tail.

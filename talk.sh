#!/usr/bin/env bash
# Jarvis voice & text launcher.
# Modes: ./talk.sh --voice | ./talk.sh --loop | ./talk.sh --ptt | ./talk.sh --text "..." | ./talk.sh --probe
set -euo pipefail

JARVIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$JARVIS_DIR"

if [ -x "/home/ahmedyidris/venv-ai/bin/python3" ]; then
  PYTHON_BIN="/home/ahmedyidris/venv-ai/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

case "${1:-}" in
  "")
    exec "$PYTHON_BIN" -m jarvis.voice --ptt
    ;;
  --loop)
    shift
    exec "$PYTHON_BIN" -m jarvis.voice --loop "$@"
    ;;
  --voice)
    shift
    exec "$PYTHON_BIN" -m jarvis.voice --voice "$@"
    ;;
  *)
    exec "$PYTHON_BIN" -m jarvis.voice "$@"
    ;;
esac

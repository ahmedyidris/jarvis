#!/usr/bin/env bash
set -euo pipefail

JARVIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$JARVIS_DIR"

if [ -x "/home/ahmedyidris/venv-ai/bin/python3" ]; then
  PYTHON_BIN="/home/ahmedyidris/venv-ai/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

if [ "$#" -eq 0 ]; then
  exec "$PYTHON_BIN" -m jarvis.voice --ptt
else
  exec "$PYTHON_BIN" -m jarvis.voice "$@"
fi

#!/usr/bin/env bash
set -euo pipefail

JARVIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$JARVIS_DIR"

PYTHON_BIN="/home/ahmedyidris/venv-ai/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"

PID_FILE="$JARVIS_DIR/data/chatterbox.pid"
LOG_FILE="$JARVIS_DIR/logs/chatterbox.log"
HEALTH_URL="http://127.0.0.1:8001/health"

mkdir -p "$JARVIS_DIR/data" "$JARVIS_DIR/logs"

is_running() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  pgrep -f "scripts/run_chatterbox_worker.py" | head -n 1 || return 1
}

case "${1:-status}" in
  start)
    if pid="$(is_running)"; then
      echo "chatterbox already running (PID $pid)"
      exit 0
    fi
    rm -f "$PID_FILE"
    nohup "$PYTHON_BIN" scripts/run_chatterbox_worker.py </dev/null >>"$LOG_FILE" 2>&1 &
    new_pid=$!
    echo "$new_pid" >"$PID_FILE"
    echo "started chatterbox (PID $new_pid), log=$LOG_FILE"
    ;;
  stop)
    if pid="$(is_running)"; then
      kill "$pid" 2>/dev/null || true
      sleep 2
      if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
      fi
      echo "stopped chatterbox (PID $pid)"
    else
      echo "chatterbox not running"
    fi
    rm -f "$PID_FILE"
    ;;
  status)
    if pid="$(is_running)"; then
      echo "chatterbox running (PID $pid)"
      curl -sS -m 3 "$HEALTH_URL" || echo "health check failed"
      echo ""
    else
      echo "chatterbox stopped"
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac

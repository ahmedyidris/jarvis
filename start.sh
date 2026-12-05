#!/usr/bin/env bash
set -euo pipefail

JARVIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$JARVIS_DIR"

if [ -x "/home/ahmedyidris/venv-ai/bin/python3" ]; then
  PYTHON_BIN="/home/ahmedyidris/venv-ai/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

mkdir -p "$JARVIS_DIR/logs"

start_service() {
  local name="$1"
  local module="$2"
  local pid_file="$JARVIS_DIR/logs/${name}.pid"
  local out_log="$JARVIS_DIR/logs/${name}-console.log"

  if [ -f "$pid_file" ]; then
    local old_pid
    old_pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
      echo "$name is already running (PID $old_pid)."
      return 0
    fi
    rm -f "$pid_file"
  fi

  nohup "$PYTHON_BIN" -m "$module" </dev/null >>"$out_log" 2>&1 &
  local new_pid=$!
  echo "$new_pid" >"$pid_file"
  echo "Started $name (PID $new_pid) using $PYTHON_BIN"
}

TARGET="${1:-all}"
case "$TARGET" in
  watcher)
    start_service "watcher" "jarvis.watch_clips"
    ;;
  scheduler)
    start_service "scheduler" "jarvis.scheduler"
    ;;
  all)
    start_service "watcher" "jarvis.watch_clips"
    if [ -f "$JARVIS_DIR/jarvis/scheduler.py" ]; then
      start_service "scheduler" "jarvis.scheduler"
    fi
    ;;
  *)
    echo "Usage: $0 [all|watcher|scheduler]"
    exit 1
    ;;
esac

if [ -f "$JARVIS_DIR/jarvis/report.py" ]; then
  "$PYTHON_BIN" -m jarvis.report || true
fi

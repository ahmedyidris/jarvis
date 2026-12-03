#!/usr/bin/env bash
set -euo pipefail

JARVIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$JARVIS_DIR"

stop_service() {
  local name="$1"
  local module="$2"
  local pid_file="$JARVIS_DIR/logs/${name}.pid"

  if [ ! -f "$pid_file" ]; then
    echo "$name is not running (no PID file)."
    return 0
  fi

  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "$name is not running (cleaned stale PID file)."
    rm -f "$pid_file"
    return 0
  fi

  local cmdline=""
  if [ -r "/proc/$pid/cmdline" ]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  fi

  if [[ "$cmdline" != *"$module"* ]]; then
    echo "PID $pid does not match $module; removing stale PID file without killing."
    rm -f "$pid_file"
    return 0
  fi

  kill -TERM "$pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pid_file"
      echo "Stopped $name (PID $pid)."
      return 0
    fi
    sleep 0.5
  done

  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$pid_file"
  echo "Force-stopped $name (PID $pid)."
}

TARGET="${1:-all}"
case "$TARGET" in
  watcher)
    stop_service "watcher" "jarvis.watch_clips"
    ;;
  scheduler)
    stop_service "scheduler" "jarvis.scheduler"
    ;;
  all)
    stop_service "watcher" "jarvis.watch_clips"
    stop_service "scheduler" "jarvis.scheduler"
    ;;
  *)
    echo "Usage: $0 [all|watcher|scheduler]"
    exit 1
    ;;
esac

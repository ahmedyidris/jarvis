"""Single-command Jarvis project progress, git, test, resource, and daemon status."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

from jarvis import queue as task_queue
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.health import read_disk_status
from jarvis.money import format_daily_line, get_daily_summary
from jarvis.providers.gemini import GeminiProvider, GeminiProviderError
from jarvis.safety import is_stopped, read_meminfo, redact_text


def _detect_phases(code_root: Path) -> list[dict[str, Any]]:
    home = code_root

    def has(*rels: str) -> bool:
        return all((home / r).exists() for r in rels)

    phases = [
        {
            "phase": "Phase 0-1: Audit & Config Scaffold",
            "status": "done" if has("config.json", "jarvis/config.py", "DECISIONS.md") else "partial",
            "weight": 5,
            "earned": 5 if has("config.json", "jarvis/config.py", "DECISIONS.md") else 2,
        },
        {
            "phase": "Phase 2: Groq Brain & Offline Fallback",
            "status": "done" if has("jarvis/brain.py") else "not started",
            "weight": 10,
            "earned": 8 if has("jarvis/brain.py") else 0,
        },
        {
            "phase": "Phase 3-4: 720x1280 Clipper & Inbox Watcher",
            "status": "done" if has("jarvis/clipper.py", "jarvis/watch_clips.py", "start.sh") else "partial",
            "weight": 10,
            "earned": 10 if has("jarvis/clipper.py", "jarvis/watch_clips.py", "start.sh") else 4,
        },
        {
            "phase": "Phase 5 & D-E: Scheduler, Digest, Daily Prep & Health",
            "status": "done" if has("jarvis/scheduler.py", "jarvis/digest.py", "jarvis/autonomy.py", "jarvis/health.py") else "partial",
            "weight": 10,
            "earned": 10 if has("jarvis/scheduler.py", "jarvis/digest.py", "jarvis/autonomy.py", "jarvis/health.py") else 5,
        },
        {
            "phase": "Phase 6: Approval Gate (Post-Approval Executors Pending)",
            "status": "partial" if has("jarvis/approvals.py") else "not started",
            "weight": 10,
            "earned": 5 if has("jarvis/approvals.py") else 0,
        },
        {
            "phase": "Phase 7: Paper-Only Trader",
            "status": "done" if has("jarvis/paper_trader.py") else "not started",
            "weight": 5,
            "earned": 5 if has("jarvis/paper_trader.py") else 0,
        },
        {
            "phase": "Phase A-B & Skills: Core Executor, Wiki+FTS5 & 17 Skills",
            "status": "done" if has("jarvis/core.py", "jarvis/memory.py", "jarvis/skills.py", "skills") else "partial",
            "weight": 15,
            "earned": 12 if has("jarvis/core.py", "jarvis/memory.py", "jarvis/skills.py", "skills") else 6,
        },
        {
            "phase": "Phase C: Voice (Kokoro/Piper/--loop/--voice/Router/Lazy EGTTS)",
            "status": "partial" if has("jarvis/voice.py", "jarvis/voice_router.py", "jarvis/engines/egtts.py", "talk.sh") else "not started",
            "weight": 10,
            "earned": 7 if has("jarvis/voice.py", "jarvis/voice_router.py", "jarvis/engines/egtts.py", "talk.sh") else 0,
        },
        {
            "phase": "Autonomy Layer (Queue, Runner, Daemon, Morning Report)",
            "status": "done" if has("jarvis/queue.py", "jarvis/runner.py", "jarvis/report.py", "jarvis-daemon", "jarvis-report", "jarvis-queue") else "partial",
            "weight": 15,
            "earned": 13 if has("jarvis/queue.py", "jarvis/runner.py", "jarvis/report.py", "jarvis-daemon", "jarvis-report", "jarvis-queue") else 5,
        },
        {
            "phase": "Money Tracker (SQLite Campaigns, Clips & Daily Alerts)",
            "status": "done" if has("jarvis/money.py", "jarvis-money") else "not started",
            "weight": 4,
            "earned": 4 if has("jarvis/money.py", "jarvis-money") else 0,
        },
        {
            "phase": "Clip Batching, Captions & Campaign Outreach",
            "status": "partial" if has("jarvis/clip_batch.py", "jarvis/captions.py", "jarvis-clips-batch") else "not started",
            "weight": 6,
            "earned": 4 if has("jarvis/clip_batch.py", "jarvis/captions.py", "jarvis-clips-batch") else 0,
        },
    ]
    return phases


def _read_git_info(home: Path) -> dict[str, str]:
    info = {"branch": "unknown", "last_commit": "unknown"}
    try:
        br = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(home),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if br.returncode == 0 and br.stdout.strip():
            info["branch"] = br.stdout.strip()
        lg = subprocess.run(
            ["git", "log", "-n", "1", "--oneline"],
            cwd=str(home),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if lg.returncode == 0 and lg.stdout.strip():
            info["last_commit"] = lg.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        pass
    return info


def _collect_test_count(home: Path) -> int | None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=str(home),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if proc.returncode == 0:
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if "collected" in line or "tests collected" in line or "test collected" in line:
                    digits = [tok for tok in line.split() if tok.isdigit()]
                    if digits:
                        return int(digits[0])
            count = sum(1 for ln in proc.stdout.splitlines() if "::test_" in ln)
            return count or None
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def _check_jarvisd(cfg: dict[str, Any]) -> dict[str, Any]:
    pid_path = get_path(cfg, "data_dir") / "jarvisd.pid"
    if not pid_path.is_file():
        return {"running": False, "pid": None, "pid_file": str(pid_path)}
    raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw.isdigit():
        return {"running": False, "pid": None, "pid_file": str(pid_path)}
    pid = int(raw)
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    if proc_cmd.is_file():
        try:
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            if "jarvis.runner" in cmd:
                return {"running": True, "pid": pid, "pid_file": str(pid_path)}
        except OSError:
            pass
    return {"running": False, "pid": pid, "pid_file": str(pid_path)}


def collect_project_status(
    cfg: dict[str, Any] | None = None,
    *,
    code_root: Path | None = None,
    test_count_override: int | None = None,
    meminfo_override: dict[str, int] | None = None,
    today_str: str | None = None,
    collect_tests_fn: Callable[[Path], int | None] | None = None,
) -> dict[str, Any]:
    """Collect read-only Jarvis project status, phase completion, git, resources, daemon, and today tasks."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    home = get_path(config, "jarvis_home")
    repo_root = (
        code_root
        if code_root is not None
        else (home if (home / "jarvis").is_dir() else Path(__file__).resolve().parent.parent)
    )

    phases = _detect_phases(repo_root)
    total_weight = sum(p["weight"] for p in phases) or 100
    earned_pct = round(sum(p["earned"] for p in phases) * 100.0 / total_weight)

    git_info = _read_git_info(repo_root)
    if test_count_override is not None:
        test_count = test_count_override
    elif collect_tests_fn is not None:
        test_count = collect_tests_fn(repo_root)
    else:
        test_count = _collect_test_count(repo_root)

    disk = read_disk_status(home, config)
    ram = meminfo_override or read_meminfo()
    daemon = _check_jarvisd(config)

    today_utc = today_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_local = today_str or datetime.now().strftime("%Y-%m-%d")
    tasks = task_queue.list(cfg=config)

    def _is_today(task: dict[str, Any]) -> bool:
        for key in ("finished_at", "started_at", "created_at", "created"):
            val = str(task.get(key) or "")
            if val.startswith(today_utc) or val.startswith(today_local):
                return True
        return False

    today_tasks = [t for t in tasks if _is_today(t)]
    queued_count = sum(1 for t in tasks if t.get("status") == "queued")
    completed_today = sum(1 for t in today_tasks if t.get("status") == "completed")
    failed_today = sum(1 for t in today_tasks if t.get("status") == "failed")
    waiting_approval = sum(1 for t in tasks if t.get("status") == "waiting_approval")
    money_summary = get_daily_summary(config)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "weighted_completion_pct": earned_pct,
        "phases": phases,
        "test_count": test_count,
        "git": git_info,
        "disk": disk,
        "ram": ram,
        "kill_switch_stopped": is_stopped(config),
        "jarvisd": daemon,
        "money": money_summary,
        "money_line": format_daily_line(money_summary),
        "tasks_today": {
            "date": today_utc,
            "queued": queued_count,
            "completed": completed_today,
            "failed": failed_today,
            "waiting_approval": waiting_approval,
        },
    }


def format_project_status(status: dict[str, Any]) -> str:
    """Format compact, readable terminal block for ./jarvis-status."""
    git = status.get("git", {})
    disk = status.get("disk", {})
    ram = status.get("ram", {})
    daemon = status.get("jarvisd", {})
    tasks = status.get("tasks_today", {})
    daemon_state = (
        f"running (PID {daemon.get('pid')})" if daemon.get("running") else "stopped"
    )
    t_count = status.get("test_count")
    tests_line = str(t_count) if t_count is not None else "skipped inside test run"

    lines = [
        f"=== JARVIS STATUS ({status.get('weighted_completion_pct', 0)}% weighted) ===",
        f"Branch: {git.get('branch', 'unknown')} | Last commit: {git.get('last_commit', 'unknown')}",
        f"Tests: {tests_line} | jarvisd: {daemon_state} | STOP file: {'ACTIVE' if status.get('kill_switch_stopped') else 'clear'}",
        f"Disk free: {disk.get('free_gb', '?')} GB ({disk.get('percent_used', '?')}% used on {disk.get('path', '')})",
        f"RAM free: {ram.get('free_mb', '?')} MB free / {ram.get('available_mb', '?')} MB available (of {ram.get('total_mb', '?')} MB)",
        (
            f"Tasks today ({tasks.get('date', '')}): queued={tasks.get('queued', 0)}, "
            f"completed={tasks.get('completed', 0)}, failed={tasks.get('failed', 0)}, "
            f"waiting_approval={tasks.get('waiting_approval', 0)}"
        ),
        str(status.get("money_line") or format_daily_line(status.get("money") or {})),
        "Phases:",
    ]
    for p in status.get("phases", []):
        lines.append(f"  - [{p['status']}] {p['phase']} ({p['earned']}%/{p['weight']}%)")
    return "\n".join(lines)


def run_live_smoke_check(
    cfg: dict[str, Any] | None = None,
    *,
    prompt: str = "Reply in one short sentence confirming Jarvis is online.",
    provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    clock_fn: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Make one live generateContent call with the configured key and measure latency."""
    config = cfg or load_config()
    factory = provider_factory or (lambda c: GeminiProvider(c))
    provider = factory(config)
    started = clock_fn()
    try:
        text, model_id, attempts = provider.chat(
            [{"role": "user", "content": prompt}],
            json_mode=False,
            max_tokens=256,
        )
        elapsed_ms = max(0, int(round((clock_fn() - started) * 1000)))
        preview = redact_text(" ".join(str(text).split()))[:80]
        if getattr(provider, "logger", None) is not None:
            in_tokens = (len(prompt) + 3) // 4
            out_tokens = (len(str(text)) + 3) // 4
            provider.logger.info(
                "Brain call provider=%s model=%s status=ok latency_ms=%d approx_tokens_in=%d approx_tokens_out=%d approx_tokens_total=%d",
                getattr(provider, "name", "gemini"),
                model_id,
                elapsed_ms,
                in_tokens,
                out_tokens,
                in_tokens + out_tokens,
            )
        return {
            "ok": True,
            "provider": getattr(provider, "name", "gemini"),
            "model": model_id,
            "latency_ms": elapsed_ms,
            "reply_preview": preview,
            "attempts": attempts,
        }
    except (GeminiProviderError, Exception) as exc:
        elapsed_ms = max(0, int(round((clock_fn() - started) * 1000)))
        return {
            "ok": False,
            "provider": getattr(provider, "name", "gemini"),
            "model": getattr(provider, "model", None),
            "latency_ms": elapsed_ms,
            "error": redact_text(str(exc)),
        }


def format_live_smoke_check(result: dict[str, Any]) -> str:
    """Format one-shot live generateContent smoke check output."""
    if result.get("ok"):
        return "\n".join(
            [
                "=== JARVIS LIVE CHECK ===",
                f"Provider: {result.get('provider', 'gemini')}",
                f"Model: {result.get('model', 'unknown')}",
                f"Latency: {result.get('latency_ms', 0)} ms",
                f"Reply: {result.get('reply_preview', '')}",
            ]
        )
    return (
        f"LIVE CHECK FAILED: {result.get('error') or 'unknown error'} "
        f"(provider={result.get('provider', 'gemini')}, "
        f"model={result.get('model') or 'unknown'}, "
        f"latency={result.get('latency_ms', 0)} ms)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print concise Jarvis project & runtime status")
    parser.add_argument("--json", action="store_true", help="Output status as JSON")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run one real Gemini generateContent smoke call and print provider/model/latency/reply",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.live:
        live = run_live_smoke_check(cfg)
        if args.json:
            print(json.dumps(live, indent=2, ensure_ascii=False))
        else:
            print(format_live_smoke_check(live))
        return 0 if live.get("ok") else 1

    st = collect_project_status(cfg)
    if args.json:
        print(json.dumps(st, indent=2, ensure_ascii=False))
    else:
        print(format_project_status(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

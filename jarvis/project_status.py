"""Single-command Jarvis project progress, git, test, resource, and daemon status."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import xml.etree.ElementTree as ET

from jarvis import queue as task_queue
from jarvis.brain import format_provider_health_line, get_provider_health_summary
from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.health import read_disk_status
from jarvis.money import format_daily_line, format_proof_ladder, get_daily_summary, get_proof_ladder
from jarvis.providers.gemini import GeminiProvider, GeminiProviderError
from jarvis.rag import format_rag_status_line, get_rag_status
from jarvis.safety import is_pid_alive, is_stopped, read_meminfo, redact_text


_PHASE_SPECS: list[dict[str, Any]] = [
    {
        "phase": "Phase 0-1: Audit & Config Scaffold",
        "files": ("config.json", "jarvis/config.py", "DECISIONS.md"),
        "weight": 5,
        "max_verified_earned": 5,
        "tests": (
            "test_phase2_env_template_permissions_and_key_loading",
            "test_runner_path_expansion_containment_and_outside_refusal",
        ),
    },
    {
        "phase": "Phase 2: Groq Brain & Offline Fallback",
        "files": ("jarvis/brain.py",),
        "weight": 10,
        "max_verified_earned": 8,
        "tests": (
            "test_phase2_brain_retry_fallback_and_offline",
            "test_phase2_gemini_env_template_and_model_discovery",
            "test_phase2_gemini_thought_parts_and_brain_latency_logging",
            "test_phase2_provider_order_gemini_first_and_fallthrough",
        ),
    },
    {
        "phase": "Phase 3-4: 720x1280 Clipper & Inbox Watcher",
        "files": ("jarvis/clipper.py", "jarvis/watch_clips.py", "start.sh"),
        "weight": 10,
        "max_verified_earned": 10,
        "tests": (
            "test_phase3_window_clamping_and_transcript_selection",
            "test_phase3_clipper_hardened_transcribe_loud_fallback_and_3072_cap",
            "test_phase3_clipper_low_language_probability_skips_and_continues_batch",
            "test_phase4_watcher_ignores_non_mp4_survives_bad_file_and_dedups",
        ),
    },
    {
        "phase": "Phase 5 & D-E: Scheduler, Digest, Daily Prep & Health",
        "files": ("jarvis/scheduler.py", "jarvis/digest.py", "jarvis/autonomy.py", "jarvis/health.py"),
        "weight": 10,
        "max_verified_earned": 10,
        "tests": (
            "test_phase5_scheduler_and_digest",
            "test_phase_d_daily_autonomy_proposals_safe_prep_approvals_and_stop",
            "test_phase_e_health_status_ram_cap_and_low_ram_cutoff",
        ),
    },
    {
        "phase": "Phase 6: Approval Gate & Executors (post_public active, high-risk fail-closed)",
        "files": ("jarvis/approvals.py", "jarvis/executors.py"),
        "weight": 10,
        "max_verified_earned": 7,
        "tests": (
            "test_phase6_approval_gate_never_auto_approves",
            "test_known_action_runs_executor_exactly_once_and_reapprove_is_idempotent",
            "test_unimplemented_and_unknown_types_return_no_executor_without_faking_success",
        ),
    },
    {
        "phase": "Phase 7: Paper-Only Trader",
        "files": ("jarvis/paper_trader.py",),
        "weight": 5,
        "max_verified_earned": 5,
        "tests": ("test_phase7_paper_trader_limits_buy_and_sell",),
    },
    {
        "phase": "Phase A-B & Skills: Core Executor, Wiki+FTS5 & 17 Skills",
        "files": ("jarvis/core.py", "jarvis/memory.py", "jarvis/skills.py", "skills"),
        "weight": 15,
        "max_verified_earned": 12,
        "tests": (
            "test_phase_a_queue_whitelist_approvals_actions_and_killswitch",
            "test_phase_b_markdown_wiki_fts5_recall_and_planner_integration",
            "test_skills_list_and_load_on_demand",
        ),
    },
    {
        "phase": "Phase C: Voice (Kokoro/Piper/--loop/--voice/Router/Lazy EGTTS)",
        "files": ("jarvis/voice.py", "jarvis/voice_router.py", "jarvis/engines/egtts.py", "talk.sh"),
        "weight": 10,
        "max_verified_earned": 7,
        "tests": (
            "test_phase_c_voice_text_stt_tts_and_killswitch",
            "test_voice_fallback_order_kokoro_piper_then_text",
            "test_voice_loop_reads_lines_answers_speaks_and_stops",
            "test_egtts_arabic_only_and_missing_model_fallback_chain",
            "test_microphone_record_silence_keypress_and_voice_loop_mode",
            "test_voice_router_manifest_routes_and_default_fallback",
        ),
    },
    {
        "phase": "Autonomy Layer (Queue, Runner, Daemon, Morning Report)",
        "files": ("jarvis/queue.py", "jarvis/runner.py", "jarvis/report.py", "jarvis-daemon", "jarvis-report", "jarvis-queue"),
        "weight": 15,
        "max_verified_earned": 13,
        "tests": (
            "test_jarvis_daemon_single_instance_idempotent_start_stop_status",
            "test_jarvis_status_live_smoke_check_without_network",
            "test_jarvis_status_output_and_cli_script",
            "test_morning_report_summarizes_queue_runs_failures_and_approvals",
            "test_queue_atomic_writes_single_pickup_and_lifecycle",
            "test_runner_build_context_missing_read_preflight_and_existing_read",
            "test_runner_deterministic_listing_handler_and_filesystem_resolution",
        ),
    },
    {
        "phase": "Money Tracker (SQLite Campaigns, Clips & Daily Alerts)",
        "files": ("jarvis/money.py", "jarvis-money"),
        "weight": 4,
        "max_verified_earned": 4,
        "tests": (
            "test_daily_money_line_in_report_status_and_jarvis_money_cli",
            "test_money_schema_campaign_clip_submit_and_empty_daily_line",
            "test_standalone_finished_clip_allows_null_campaign_and_migrates_legacy_db",
        ),
    },
    {
        "phase": "Clip Batching, Captions & Campaign Outreach",
        "files": ("jarvis/clip_batch.py", "jarvis/captions.py", "jarvis-clips-batch"),
        "weight": 6,
        "max_verified_earned": 4,
        "tests": (
            "test_batch_three_clips_middle_corrupt_moves_only_valid_to_done",
            "test_select_sentence_segments_lookahead_avoids_short_orphan_and_respects_bounds",
            "test_frame_diff_check_blank_bright_unsafe_and_valid",
            "test_ten_real_phrases_fit_two_lines_within_40px_margins",
            "test_no_faster_whisper_or_model_load_failure_is_failed_with_reason",
            "test_zero_words_wrong_language_and_unknown_prob_gates",
            "test_manifest_flushed_after_every_clip_survives_mid_batch_abort",
            "test_deterministic_clip_name_hashes_file_content_and_done_refuses_overwrite",
        ),
    },
]


def _run_phase_tests(home: Path) -> dict[str, bool] | None:
    """Execute pytest with JUnit XML output and map test method names to pass/fail booleans."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if not (home / "tests").is_dir():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="jarvis_status_pytest_") as tmp_dir:
            xml_path = Path(tmp_dir) / "report.xml"
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", f"--junitxml={xml_path}"],
                cwd=str(home),
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if not xml_path.is_file():
                return None
            tree = ET.parse(xml_path)
            outcomes: dict[str, bool] = {}
            for tc in tree.getroot().iter("testcase"):
                name = str(tc.attrib.get("name") or "").strip()
                if not name:
                    continue
                failed = any(tc.find(tag) is not None for tag in ("failure", "error", "skipped"))
                outcomes[name] = not failed
            return outcomes
    except (subprocess.SubprocessError, ET.ParseError, OSError):
        return None


def _detect_phases(
    code_root: Path,
    *,
    test_results: dict[str, bool] | None = None,
) -> list[dict[str, Any]]:
    home = code_root

    def has(*rels: str) -> bool:
        return all((home / r).exists() for r in rels)

    phases: list[dict[str, Any]] = []
    for spec in _PHASE_SPECS:
        files_ok = has(*spec["files"])
        req_tests = tuple(spec["tests"])
        weight = int(spec["weight"])
        max_cap = int(spec["max_verified_earned"])
        total = len(req_tests)

        if test_results is None:
            earned = 0
            passed = 0
            status = "unverified" if files_ok else "not started"
        else:
            passed = sum(1 for t in req_tests if test_results.get(t) is True)
            if not files_ok:
                earned = 0
                status = "not started"
            elif total == 0 or passed == 0:
                earned = 0
                status = "failing"
            else:
                earned = int(round(max_cap * (passed / total)))
                status = "done" if earned >= weight else "partial"

        phases.append(
            {
                "phase": spec["phase"],
                "status": status,
                "weight": weight,
                "earned": earned,
                "tests_passed": passed,
                "tests_total": total,
                "files_present": files_ok,
            }
        )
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



def _get_proc_start_epoch(pid: int) -> int | None:
    """Best-effort Linux process start time in epoch seconds from /proc/<pid>/stat."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen == -1:
            return None
        fields = raw[rparen + 2 :].split()
        # starttime is field 22 in /proc/<pid>/stat (index 19 after comm)
        starttime_ticks = int(fields[19])
        clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        btime = None
        stat_kernel = Path("/proc/stat")
        if stat_kernel.is_file():
            for line in stat_kernel.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("btime "):
                    btime = int(line.split()[1])
                    break
        if btime is None or clk_tck <= 0:
            return None
        return btime + (starttime_ticks // clk_tck)
    except (OSError, ValueError, IndexError):
        return None


def _get_head_commit_epoch(repo_dir: Path) -> int | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "log", "-1", "--format=%ct", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = res.stdout.strip()
        return int(out) if res.returncode == 0 and out.isdigit() else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

def _check_jarvisd(cfg: dict[str, Any]) -> dict[str, Any]:
    pid_path = get_path(cfg, "data_dir") / "jarvisd.pid"
    if not pid_path.is_file():
        return {"running": False, "pid": None, "pid_file": str(pid_path)}
    raw = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw.isdigit():
        return {"running": False, "pid": None, "pid_file": str(pid_path)}
    pid = int(raw)
    if os.name != "nt":
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.is_file():
            try:
                cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                if "jarvis.runner" in cmd:
                    start_ts = _get_proc_start_epoch(pid)
                    head_ts = _get_head_commit_epoch(Path(__file__).resolve().parent.parent)
                    stale = bool(start_ts is not None and head_ts is not None and start_ts < head_ts)
                    return {
                        "running": True,
                        "pid": pid,
                        "pid_file": str(pid_path),
                        "stale": stale,
                    }
            except OSError:
                pass
        elif not Path("/proc").is_dir() and is_pid_alive(pid):
            return {"running": True, "pid": pid, "pid_file": str(pid_path)}
    elif is_pid_alive(pid):
        return {"running": True, "pid": pid, "pid_file": str(pid_path)}
    return {"running": False, "pid": pid, "pid_file": str(pid_path)}


def _check_dashboard_status(cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.web_dashboard import get_dashboard_status

    return get_dashboard_status(cfg)


def _check_voice_status(cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.voice import get_voice_status_summary

    return get_voice_status_summary(cfg)


def _format_voice_line(voice_summary: dict[str, Any] | None) -> str:
    from jarvis.voice import format_voice_status_line

    return format_voice_status_line(voice_summary)


def _check_proposals_status(cfg: dict[str, Any]) -> dict[str, int]:
    from jarvis.self_improve import get_proposal_counts

    return get_proposal_counts(cfg)


def _format_proposals_line(counts: dict[str, Any] | None) -> str:
    from jarvis.self_improve import format_proposals_status_line

    return format_proposals_status_line(counts)


def _check_security_status(cfg: dict[str, Any], *, repo_root: Path | None = None) -> dict[str, Any]:
    from jarvis.security_audit import run_security_audit

    return run_security_audit(cfg, repo_root=repo_root)


def _format_security_line(security_report: dict[str, Any] | None) -> str:
    from jarvis.security_audit import format_security_status_line

    return format_security_status_line(security_report)


def _check_router_status(
    cfg: dict[str, Any],
    *,
    available_ram_mb: int | None = None,
    breaker_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from jarvis.model_router import select_model

    return select_model(
        task_type="chat",
        available_ram_mb=available_ram_mb,
        breaker_state=breaker_state,
        config=cfg,
        probe_ollama=False,
    )


def _format_router_line(decision: dict[str, Any] | None) -> str:
    from jarvis.model_router import format_router_status_line

    return format_router_status_line(decision)


def collect_project_status(
    cfg: dict[str, Any] | None = None,
    *,
    code_root: Path | None = None,
    test_count_override: int | None = None,
    test_results_override: dict[str, bool] | None = None,
    skip_tests: bool = False,
    meminfo_override: dict[str, int] | None = None,
    today_str: str | None = None,
    collect_tests_fn: Callable[[Path], int | None] | None = None,
    run_tests_fn: Callable[[Path], dict[str, bool] | None] | None = None,
) -> dict[str, Any]:
    """Collect Jarvis project status, test-verified phase scores, git, resources, daemon, and today tasks."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    home = get_path(config, "jarvis_home")
    repo_root = (
        code_root
        if code_root is not None
        else (home if (home / "jarvis").is_dir() else Path(__file__).resolve().parent.parent)
    )

    if test_results_override is not None:
        test_results: dict[str, bool] | None = test_results_override
    elif skip_tests:
        test_results = None
    elif run_tests_fn is not None:
        test_results = run_tests_fn(repo_root)
    else:
        test_results = _run_phase_tests(repo_root)

    phases = _detect_phases(repo_root, test_results=test_results)
    total_weight = sum(p["weight"] for p in phases) or 100
    earned_pct = round(sum(p["earned"] for p in phases) * 100.0 / total_weight)

    git_info = _read_git_info(repo_root)
    if test_count_override is not None:
        test_count = test_count_override
    elif test_results is not None:
        test_count = len(test_results)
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
    proof_ladder = get_proof_ladder(config)
    provider_health = get_provider_health_summary(config)
    rag_status = get_rag_status(config)
    dashboard = _check_dashboard_status(config)
    voice_status = _check_voice_status(config)
    proposals_status = _check_proposals_status(config)
    security_status = _check_security_status(config, repo_root=repo_root)
    router_status = _check_router_status(
        config,
        available_ram_mb=ram.get("available_mb"),
        breaker_state=provider_health,
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tests_verified": test_results is not None,
        "weighted_completion_pct": earned_pct,
        "proof_ladder": proof_ladder,
        "provider_health": provider_health,
        "rag": rag_status,
        "dashboard": dashboard,
        "voice": voice_status,
        "proposals": proposals_status,
        "security": security_status,
        "router": router_status,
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
    if daemon.get("running"):
        stale_suffix = " [STALE]" if daemon.get("stale") else ""
        daemon_state = f"running (PID {daemon.get('pid')}){stale_suffix}"
    else:
        daemon_state = "stopped"
    t_count = status.get("test_count")
    tests_line = str(t_count) if t_count is not None else "skipped inside test run"

    if status.get("tests_verified"):
        header = "=== JARVIS TEST-VERIFIED CHECKLIST ==="
    else:
        header = "=== JARVIS FILE CHECKLIST ONLY (tests not run) ==="

    dashboard = status.get("dashboard") or {}
    if dashboard.get("running"):
        dashboard_line = f"Dashboard: running (PID {dashboard.get('pid')}) at {dashboard.get('url', '')}"
    else:
        dashboard_line = f"Dashboard: stopped ({dashboard.get('url', '')})"

    ladder_block = format_proof_ladder(status.get("proof_ladder") or {})
    lines = [
        ladder_block,
        "",
        header,
        f"Branch: {git.get('branch', 'unknown')} | Last commit: {git.get('last_commit', 'unknown')}",
        f"Tests: {tests_line} | jarvisd: {daemon_state} | STOP file: {'ACTIVE' if status.get('kill_switch_stopped') else 'clear'}",
        dashboard_line,
        f"Disk free: {disk.get('free_gb', '?')} GB ({disk.get('percent_used', '?')}% used on {disk.get('path', '')})",
        f"RAM free: {ram.get('free_mb', '?')} MB free / {ram.get('available_mb', '?')} MB available (of {ram.get('total_mb', '?')} MB)",
        (
            f"Tasks today ({tasks.get('date', '')}): queued={tasks.get('queued', 0)}, "
            f"completed={tasks.get('completed', 0)}, failed={tasks.get('failed', 0)}, "
            f"waiting_approval={tasks.get('waiting_approval', 0)}"
        ),
        str(status.get("money_line") or format_daily_line(status.get("money") or {})),
        format_provider_health_line(status.get("provider_health") or {}),
        format_rag_status_line(status.get("rag") or {}),
        _format_voice_line(status.get("voice") or {}),
        _format_proposals_line(status.get("proposals") or {}),
        _format_security_line(status.get("security") or {}),
        _format_router_line(status.get("router") or {}),
        "Phase Checklist:",
    ]
    for p in status.get("phases", []):
        lines.append(
            f"  - [{p['status']}] {p['phase']} ({p.get('tests_passed', 0)}/{p.get('tests_total', 0)} tests)"
        )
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
    parser.add_argument(
        "--no-tests",
        action="store_true",
        help="Print file checklist only without running pytest verification",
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

    st = collect_project_status(cfg, skip_tests=args.no_tests)
    if args.json:
        print(json.dumps(st, indent=2, ensure_ascii=False))
    else:
        print(format_project_status(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Gated self-improvement proposal runner for Jarvis (never mutates live code).

Inspects failed tasks, runner/daemon error logs, and non-network status signals
(redacting secrets via jarvis/safety.py) to draft structured, human-reviewable
proposals under data/proposals/<id>/ (proposal.json, summary.md, optional patch.diff).

HARD SAFETY RULES:
- Abort immediately if ~/jarvis/STOP exists.
- Never write or modify source files under jarvis/ or auto-commit.
- Never auto-approve or weaken jarvis/approvals.py; reject any patch targeting
  approvals.py, approvals/, .env, or paths escaping the repo root.
- Never run sandbox tests against the live working tree; only verify inside an
  isolated temporary copy.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable
import uuid

from jarvis import queue as task_queue
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.project_status import collect_project_status
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    assert_not_stopped,
    redact_text,
    sanitize_record,
)

DEFAULT_MAX_PROPOSALS_PER_DAY = 2
_FORBIDDEN_PATCH_SEGMENTS = ("..", ".env", "approvals/", "approvals\\", "approvals.py", ".git/")
_ERR_LINE_RE = re.compile(r"\b(error|exception|traceback|critical|failed|lowmemoryerror|killswitch)\b", re.IGNORECASE)


def _self_improve_cfg(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    raw = config.get("self_improve")
    return dict(raw) if isinstance(raw, dict) else {}


def resolve_proposals_dir(cfg: dict[str, Any] | None = None) -> Path:
    """Resolve data/proposals/ inside the configured Jarvis data_dir."""
    config = cfg or load_config()
    resolved = config.get("_resolved_paths")
    if isinstance(resolved, dict) and resolved.get("proposals_dir"):
        return Path(resolved["proposals_dir"])
    return get_path(config, "data_dir") / "proposals"


def _tail_error_lines(path: Path, *, max_scan: int = 200, max_hits: int = 10) -> list[str]:
    if not path.is_file():
        return []
    buf: deque[str] = deque(maxlen=max_scan)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    buf.append(line.rstrip("\r\n"))
    except OSError:
        return []
    hits: list[str] = []
    for raw in buf:
        if _ERR_LINE_RE.search(raw):
            hits.append(redact_text(raw, preserve_home=True)[:240])
    return hits[-max_hits:]


def collect_diagnostic_signals(cfg: dict[str, Any] | None = None, *, max_items: int = 12) -> dict[str, Any]:
    """Read recent failed tasks, runner/daemon error logs, and status signals cleanly (no network)."""
    config = cfg or load_config()
    logs_dir = get_path(config, "logs_dir")

    all_tasks = task_queue.list(cfg=config)
    failed_tasks: list[dict[str, Any]] = []
    for t in [item for item in all_tasks if item.get("status") == "failed"][-max_items:]:
        res = t.get("result")
        reason = res.get("reason") or res.get("error") if isinstance(res, dict) else str(res or "")
        failed_tasks.append(
            {
                "id": str(t.get("id") or ""),
                "goal": redact_text(str(t.get("text") or t.get("goal") or ""), preserve_home=True)[:160],
                "reason": redact_text(str(reason or ""), preserve_home=True)[:220],
                "attempts": int(t.get("attempts") or 0),
            }
        )

    runner_errors: list[dict[str, Any]] = []
    runner_dir = logs_dir / "runner"
    if runner_dir.is_dir():
        for log_file in sorted(runner_dir.glob("*.log"), key=lambda p: p.name)[-3:]:
            for raw in _tail_error_lines(log_file, max_hits=max_items):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and str(parsed.get("status") or "").lower() in ("failed", "error"):
                        runner_errors.append(
                            {
                                "file": log_file.name,
                                "action": parsed.get("action"),
                                "status": parsed.get("status"),
                                "detail": sanitize_record(parsed.get("detail") or {}, preserve_home=True),
                            }
                        )
                        continue
                except json.JSONDecodeError:
                    pass
                runner_errors.append({"file": log_file.name, "line": raw})
    runner_errors = runner_errors[-max_items:]

    daemon_errors = _tail_error_lines(logs_dir / "daemon.log", max_hits=max_items)
    brain_errors = _tail_error_lines(logs_dir / "brain.log", max_hits=max_items)

    action_errors: list[dict[str, Any]] = []
    actions_file = logs_dir / "actions.jsonl"
    if actions_file.is_file():
        tail: deque[str] = deque(maxlen=max_items * 6)
        with actions_file.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    tail.append(line)
        for line in tail:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            if str(row.get("status") or "") in ("failed", "error", "no_executor"):
                action_errors.append(
                    sanitize_record(
                        {
                            "timestamp": row.get("timestamp"),
                            "action": row.get("action"),
                            "status": row.get("status"),
                            "detail": row.get("detail"),
                        },
                        preserve_home=True,
                    )
                )
    action_errors = action_errors[-max_items:]

    status = collect_project_status(
        config,
        skip_tests=True,
        collect_tests_fn=lambda _r: None,
    )
    provider_warnings: list[str] = []
    for pname, info in sorted((status.get("provider_health") or {}).items()):
        if isinstance(info, dict):
            if info.get("cooling_down"):
                provider_warnings.append(f"{pname}: cooling down ({info.get('cooldown_remaining_s', 0)}s)")
            elif info.get("cap_reached"):
                provider_warnings.append(f"{pname}: daily cap reached ({info.get('calls_today')}/{info.get('daily_cap')})")

    ram_avail = (status.get("ram") or {}).get("available_mb")
    ram_low = isinstance(ram_avail, int) and ram_avail < int((config.get("health") or {}).get("heavy_job_min_available_ram_mb", 900))

    return sanitize_record(
        {
            "failed_tasks": failed_tasks,
            "runner_errors": runner_errors,
            "daemon_errors": daemon_errors,
            "brain_errors": brain_errors,
            "action_errors": action_errors,
            "provider_warnings": provider_warnings,
            "low_ram_warning": f"Available RAM low: {ram_avail} MB" if ram_low else None,
            "rag_mode": (status.get("rag") or {}).get("mode", "fts5_only"),
            "waiting_approvals": int((status.get("tasks_today") or {}).get("waiting_approval", 0)),
        },
        preserve_home=True,
    )


def _has_actionable_signals(signals: dict[str, Any]) -> bool:
    return any(
        bool(signals.get(k))
        for k in (
            "failed_tasks",
            "runner_errors",
            "daemon_errors",
            "brain_errors",
            "action_errors",
            "provider_warnings",
            "low_ram_warning",
        )
    )


def _signal_fingerprint(signals: dict[str, Any]) -> str:
    norm_providers = [
        str(w).split(" (", 1)[0] if "cooling down (" in str(w) else str(w)
        for w in (signals.get("provider_warnings") or [])
    ]
    core = {
        "failed_tasks": [(f.get("goal"), f.get("reason")) for f in signals.get("failed_tasks") or []],
        "runner_errors": signals.get("runner_errors") or [],
        "daemon_errors": signals.get("daemon_errors") or [],
        "action_errors": [(a.get("action"), a.get("status")) for a in signals.get("action_errors") or []],
        "provider_warnings": norm_providers,
        "low_ram_warning": bool(signals.get("low_ram_warning")),
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def validate_patch_diff(patch_diff: str) -> tuple[bool, list[str], str]:
    """Validate optional unified patch.diff stays strictly safe and touches no forbidden paths."""
    clean = str(patch_diff or "").strip()
    if not clean:
        return True, [], ""

    targets: list[str] = []
    for line in clean.splitlines():
        if line.startswith("--- ") or line.startswith("+++ "):
            raw_path = line[4:].split("\t", 1)[0].strip()
            if raw_path in ("/dev/null", "dev/null"):
                continue
            rel = raw_path[2:] if raw_path.startswith(("a/", "b/")) else raw_path
            norm = rel.replace("\\", "/").lstrip("./")
            if not norm or rel.startswith("/") or ":" in rel.split("/")[0]:
                return False, targets, f"Unsafe absolute or invalid path in diff: {raw_path}"
            lowered = norm.lower()
            if any(bad in lowered for bad in _FORBIDDEN_PATCH_SEGMENTS):
                return False, targets, f"Forbidden target path in patch diff: {norm}"
            if norm not in targets:
                targets.append(norm)

    if not targets:
        return False, targets, "Diff contained no valid relative target file headers"
    return True, targets, ""


def _build_deterministic_proposal(signals: dict[str, Any]) -> dict[str, Any]:
    failed = signals.get("failed_tasks") or []
    runner_err = signals.get("runner_errors") or []
    daemon_err = signals.get("daemon_errors") or []
    action_err = signals.get("action_errors") or []
    prov_warn = signals.get("provider_warnings") or []
    low_ram = signals.get("low_ram_warning")

    target_files: list[str] = []
    verification_tests: list[str] = []

    if failed or runner_err:
        title = f"Investigate {max(len(failed), len(runner_err))} recent runner/task failure(s)"
        top = failed[-1] if failed else runner_err[-1]
        problem = f"Recent task execution errors detected: {redact_text(json.dumps(top, ensure_ascii=False), preserve_home=True)[:220]}"
        proposed_change = (
            "Review failed task preflight paths or command constraints in jarvis/runner.py, "
            "verify expected workspace inputs exist, and add a regression test for the failing pattern."
        )
        target_files = ["jarvis/runner.py"]
        verification_tests = ["tests/test_jarvis_autonomy.py"]
    elif prov_warn:
        title = "Review provider rate-limit cooldown / daily cap pressure"
        problem = "; ".join(str(x) for x in prov_warn)
        proposed_change = (
            "Tune brain.circuit_breaker thresholds/caps in config.json or route background summarization "
            "to fallback/offline mode during quota pressure."
        )
        target_files = ["jarvis/brain.py", "config.json"]
        verification_tests = ["tests/test_jarvis_breaker.py"]
    elif daemon_err or action_err:
        title = "Investigate daemon/action errors in logs"
        sample = daemon_err[-1] if daemon_err else json.dumps(action_err[-1], ensure_ascii=False)
        problem = f"Errors recorded in daemon or action logs: {redact_text(str(sample), preserve_home=True)[:220]}"
        proposed_change = "Inspect error source module and tighten error recovery / logging guards."
        target_files = ["jarvis/resilience.py"]
        verification_tests = ["tests/test_jarvis_resilience.py"]
    else:
        title = "Mitigate low RAM headroom condition"
        problem = str(low_ram or "Low available system memory warning")
        proposed_change = "Defer heavy clip/ASR jobs until MemAvailable recovers or tighten health thresholds in config.json."
        target_files = ["jarvis/safety.py", "config.json"]
        verification_tests = ["tests/test_jarvis_core.py"]

    return {
        "title": title,
        "problem": problem,
        "proposed_change": proposed_change,
        "target_files": target_files,
        "verification_tests": verification_tests,
        "patch_diff": "",
    }


def _clean_proposal_id(raw_id: str) -> str:
    clean = str(raw_id or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        return ""
    return clean


def list_proposals(cfg: dict[str, Any] | None = None, *, status: str | None = None) -> list[dict[str, Any]]:
    """List saved improvement proposals sorted newest-first."""
    config = cfg or load_config()
    pdir = resolve_proposals_dir(config)
    if not pdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(pdir.iterdir(), key=lambda p: p.name, reverse=True):
        meta_path = sub / "proposal.json"
        if not sub.is_dir() or not meta_path.is_file():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if status and data.get("status") != status:
            continue
        out.append(sanitize_record(data, preserve_home=True))
    return out


def get_proposal(proposal_id: str, cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return full proposal metadata + summary.md + patch.diff for one proposal ID."""
    clean_id = _clean_proposal_id(proposal_id)
    if not clean_id:
        return None
    config = cfg or load_config()
    prop_dir = resolve_proposals_dir(config) / clean_id
    meta_path = prop_dir / "proposal.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    summary_path = prop_dir / "summary.md"
    patch_path = prop_dir / "patch.diff"
    data["summary_md"] = summary_path.read_text(encoding="utf-8", errors="replace") if summary_path.is_file() else ""
    data["patch_diff"] = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""
    data["proposal_dir"] = str(prop_dir)
    return sanitize_record(data, preserve_home=True)


def get_proposal_counts(cfg: dict[str, Any] | None = None) -> dict[str, int]:
    """Return counts of pending, sandbox-verified, and total proposals cleanly."""
    all_props = list_proposals(cfg)
    pending = sum(1 for p in all_props if p.get("status") == "pending_review")
    verified = sum(1 for p in all_props if isinstance(p.get("sandbox_verified"), dict) and p["sandbox_verified"].get("ok"))
    return {"pending": pending, "verified": verified, "total": len(all_props)}


def format_proposals_status_line(counts: dict[str, Any] | None) -> str:
    """Format concise proposal queue count for ./jarvis-status."""
    pending = int((counts or {}).get("pending", 0))
    return f"Proposals: {pending} pending"


def run_proposal_cycle(
    cfg: dict[str, Any] | None = None,
    *,
    brain: Any = None,
    use_llm: bool = True,
    patch_diff: str | None = None,
    now_dt: datetime | None = None,
    force: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Inspect diagnostics/logs and write one bounded reviewable proposal under data/proposals/<id>/."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = logger or setup_logger("jarvis.self_improve", get_path(config, "logs_dir") / "self_improve.log")
    assert_not_stopped(config, "self-improvement proposal cycle")

    si_cfg = _self_improve_cfg(config)
    max_per_day = max(1, int(si_cfg.get("max_proposals_per_day", DEFAULT_MAX_PROPOSALS_PER_DAY)))
    now = now_dt or datetime.now(timezone.utc)
    today_prefix = now.strftime("%Y-%m-%d")

    existing = list_proposals(config)
    today_count = sum(1 for p in existing if str(p.get("created_at") or "").startswith(today_prefix))
    if not force and today_count >= max_per_day:
        return {
            "ok": True,
            "created": False,
            "reason": "daily_limit_reached",
            "today_count": today_count,
            "max_proposals_per_day": max_per_day,
        }

    signals = collect_diagnostic_signals(config)
    if not force and not _has_actionable_signals(signals):
        return {"ok": True, "created": False, "reason": "no_actionable_signals"}

    fp = _signal_fingerprint(signals)
    if not force and any(p.get("signal_fingerprint") == fp and p.get("status") == "pending_review" for p in existing):
        return {"ok": True, "created": False, "reason": "duplicate_signal", "signal_fingerprint": fp}

    draft = _build_deterministic_proposal(signals)
    source_mode = "deterministic_fallback"

    if use_llm:
        client = brain
        if client is None:
            try:
                from jarvis.brain import GroqBrain, get_provider_health_summary

                health = get_provider_health_summary(config, now_epoch=now.timestamp())
                all_down = all(
                    bool((health.get(p) or {}).get("cooling_down") or (health.get(p) or {}).get("cap_reached"))
                    for p in ("gemini", "groq")
                )
                if not all_down:
                    client = GroqBrain(config, logger=log)
            except Exception:
                client = None
        if client is not None:
            try:
                sig_json = redact_text(json.dumps(signals, ensure_ascii=False), preserve_home=True)[:2800]
                res = client.ask_json(
                    (
                        "You diagnose Jarvis issues safely. Given redacted diagnostics JSON, propose ONE small, safe code or "
                        "config improvement. NEVER propose touching approvals.py or .env. Reply strictly JSON with keys: "
                        "title, problem, proposed_change, target_files (list), verification_tests (list), patch_diff (optional unified diff string)."
                    ),
                    f"Diagnostics:\n{sig_json}",
                    max_tokens=500,
                )
                if getattr(res, "ok", False) and isinstance(getattr(res, "parsed_json", None), dict):
                    llm_obj = res.parsed_json
                    draft["title"] = redact_text(str(llm_obj.get("title") or draft["title"]), preserve_home=True)[:120]
                    draft["problem"] = redact_text(str(llm_obj.get("problem") or draft["problem"]), preserve_home=True)[:500]
                    draft["proposed_change"] = redact_text(str(llm_obj.get("proposed_change") or draft["proposed_change"]), preserve_home=True)[:800]
                    if isinstance(llm_obj.get("target_files"), list) and llm_obj["target_files"]:
                        draft["target_files"] = [str(x) for x in llm_obj["target_files"][:6]]
                    if isinstance(llm_obj.get("verification_tests"), list) and llm_obj["verification_tests"]:
                        draft["verification_tests"] = [str(x) for x in llm_obj["verification_tests"][:4]]
                    if isinstance(llm_obj.get("patch_diff"), str) and llm_obj["patch_diff"].strip():
                        draft["patch_diff"] = llm_obj["patch_diff"]
                    prov = str(getattr(res, "provider", "") or "llm")
                    mod = str(getattr(res, "model", "") or "unknown")
                    source_mode = f"llm:{prov}:{mod}"
            except Exception as exc:
                log.warning("Self-improve LLM draft unavailable (%s); using deterministic fallback.", redact_text(str(exc)))

    raw_patch = patch_diff if patch_diff is not None else str(draft.get("patch_diff") or "")
    safe_patch = ""
    if raw_patch.strip():
        ok_diff, patch_targets, diff_err = validate_patch_diff(raw_patch)
        if ok_diff:
            safe_patch = redact_text(raw_patch, preserve_home=True).rstrip() + "\n"
            for tgt in patch_targets:
                if tgt not in draft["target_files"]:
                    draft["target_files"].append(tgt)
        else:
            log.warning("Dropped unsafe proposal patch.diff: %s", diff_err)

    prop_id = f"prop_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    prop_dir = resolve_proposals_dir(config) / prop_id
    prop_dir.mkdir(parents=True, exist_ok=True)

    meta = sanitize_record(
        {
            "id": prop_id,
            "created_at": now.isoformat(timespec="seconds"),
            "status": "pending_review",
            "title": draft["title"],
            "source_mode": source_mode,
            "signal_fingerprint": fp,
            "problem": draft["problem"],
            "proposed_change": draft["proposed_change"],
            "target_files": draft["target_files"],
            "verification_tests": draft["verification_tests"],
            "has_patch": bool(safe_patch),
            "sandbox_verified": None,
            "signals_summary": {
                "failed_tasks": len(signals.get("failed_tasks") or []),
                "runner_errors": len(signals.get("runner_errors") or []),
                "daemon_errors": len(signals.get("daemon_errors") or []),
                "action_errors": len(signals.get("action_errors") or []),
                "provider_warnings": signals.get("provider_warnings") or [],
                "low_ram_warning": signals.get("low_ram_warning"),
            },
            "instructions": "Review manually in data/proposals/. Jarvis never auto-applies or auto-commits proposals.",
        },
        preserve_home=True,
    )

    summary_lines = [
        f"# Proposal `{prop_id}`: {meta['title']}",
        "",
        f"- Created: {meta['created_at']}",
        f"- Mode: `{source_mode}`",
        "- Status: `pending_review` (never auto-applied)",
        f"- Target files: {', '.join(meta['target_files']) or 'unspecified'}",
        f"- Suggested tests: {', '.join(meta['verification_tests']) or 'pytest'}",
        "",
        "## Problem",
        meta["problem"],
        "",
        "## Proposed Change",
        meta["proposed_change"],
        "",
        "## Diagnostic Counts",
        f"- Failed tasks: {meta['signals_summary']['failed_tasks']}",
        f"- Runner error log entries: {meta['signals_summary']['runner_errors']}",
        f"- Daemon error lines: {meta['signals_summary']['daemon_errors']}",
        f"- Action audit errors: {meta['signals_summary']['action_errors']}",
    ]
    if signals.get("failed_tasks"):
        summary_lines.extend(["", "## Sample Failed Tasks"])
        for ft in signals["failed_tasks"][-5:]:
            summary_lines.append(f"- `{ft['id']}`: {ft['goal']} -> {ft['reason']}")
    if safe_patch:
        summary_lines.extend(["", "## Patch", "See `patch.diff` in this proposal folder."])

    (prop_dir / "summary.md").write_text(redact_text("\n".join(summary_lines).strip() + "\n", preserve_home=True), encoding="utf-8")
    if safe_patch:
        (prop_dir / "patch.diff").write_text(safe_patch, encoding="utf-8")
    tmp_json = prop_dir / f".proposal.{os.getpid()}.tmp"
    tmp_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, prop_dir / "proposal.json")

    append_action(
        action="self_improve_propose",
        risk_level="safe_local",
        status="ok",
        detail={"proposal_id": prop_id, "source_mode": source_mode, "has_patch": bool(safe_patch)},
        cfg=config,
    )
    log.info("Created proposal %s (%s, has_patch=%s)", prop_id, source_mode, bool(safe_patch))
    return {"ok": True, "created": True, "proposal": meta, "proposal_dir": str(prop_dir)}


def verify_proposal_in_sandbox(
    proposal_id: str,
    cfg: dict[str, Any] | None = None,
    *,
    pytest_args: list[str] | None = None,
    subprocess_run: Callable[..., Any] | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    """Copy repo code into a temp sandbox, apply patch.diff there (never live!), and run targeted pytest."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = setup_logger("jarvis.self_improve", get_path(config, "logs_dir") / "self_improve.log")
    assert_not_stopped(config, f"sandbox verify {proposal_id}")

    proposal = get_proposal(proposal_id, config)
    if proposal is None:
        return {"ok": False, "error": f"Proposal not found: {proposal_id}"}

    patch_text = str(proposal.get("patch_diff") or "")
    if patch_text.strip():
        ok_diff, _, diff_err = validate_patch_diff(patch_text)
        if not ok_diff:
            return {"ok": False, "id": proposal_id, "error": f"Refused unsafe patch: {diff_err}"}

    runner = subprocess_run or subprocess.run
    repo_root = get_path(config, "jarvis_home")
    if not (repo_root / "jarvis").is_dir():
        repo_root = Path(__file__).resolve().parent.parent

    targets = list(pytest_args or proposal.get("verification_tests") or [])
    with tempfile.TemporaryDirectory(prefix="jarvis_si_sandbox_") as tmp_str:
        sandbox = Path(tmp_str) / "repo"
        sandbox.mkdir(parents=True, exist_ok=True)
        for folder in ("jarvis", "tests"):
            src_dir = repo_root / folder
            if src_dir.is_dir():
                shutil.copytree(src_dir, sandbox / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
        for fname in ("config.json", "pyproject.toml", "pytest.ini"):
            fsrc = repo_root / fname
            if fsrc.is_file():
                shutil.copy2(fsrc, sandbox / fname)

        if patch_text.strip():
            patch_proc = runner(
                ["patch", "-p1", "--batch", "--no-backup-if-mismatch"],
                cwd=str(sandbox),
                input=patch_text,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if patch_proc.returncode != 0:
                err_out = redact_text((patch_proc.stdout or "") + "\n" + (patch_proc.stderr or ""))[-400:]
                return {"ok": False, "id": proposal_id, "stage": "patch_apply", "returncode": patch_proc.returncode, "output": err_out}

        cmd = [sys.executable, "-m", "pytest", *targets, "-q"]
        env = {
            "JARVIS_HOME_DIR": str(sandbox),
            "PYTHONPATH": str(sandbox),
            "PATH": os.environ.get("PATH", os.defpath),
        }
        for win_key in ("SYSTEMROOT", "COMSPEC", "TEMP", "TMP"):
            if win_key in os.environ:
                env[win_key] = os.environ[win_key]
        proc = runner(
            cmd,
            cwd=str(sandbox),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        out_tail = redact_text(((proc.stdout or "") + "\n" + (proc.stderr or "")).strip())[-500:]
        verified = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tests": targets or ["all"],
            "output_tail": out_tail,
        }

    prop_dir = resolve_proposals_dir(config) / _clean_proposal_id(proposal_id)
    meta_path = prop_dir / "proposal.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["sandbox_verified"] = verified
        tmp_meta = prop_dir / f".proposal.{os.getpid()}.tmp"
        tmp_meta.write_text(json.dumps(sanitize_record(meta, preserve_home=True), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    log.info("Sandbox verified %s: ok=%s rc=%d", proposal_id, verified["ok"], verified["returncode"])
    return {"id": proposal_id, **verified}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis-propose",
        description="Inspect diagnostics and manage review-only Jarvis improvement proposals.",
    )
    sub = parser.add_subparsers(dest="cmd")

    p_list = sub.add_parser("list", help="List saved improvement proposals")
    p_list.add_argument("--status", default=None, help="Filter by status (e.g. pending_review)")

    p_run = sub.add_parser("run", help="Draft one proposal from failed tasks/error logs without modifying live code")
    p_run.add_argument("--no-llm", action="store_true", help="Force deterministic offline fallback summary")
    p_run.add_argument("--force", action="store_true", help="Bypass daily cap and duplicate fingerprint checks")

    p_show = sub.add_parser("show", help="Show proposal metadata, summary.md, and patch.diff")
    p_show.add_argument("id", help="Proposal ID under data/proposals/")

    p_ver = sub.add_parser("verify", help="Apply proposal patch in an isolated temp copy and run targeted pytest")
    p_ver.add_argument("id", help="Proposal ID under data/proposals/")

    args = parser.parse_args(argv)
    cfg = load_config()
    cmd = args.cmd or "list"

    try:
        if cmd == "list":
            props = list_proposals(cfg, status=getattr(args, "status", None))
            print(json.dumps({"counts": get_proposal_counts(cfg), "proposals": props}, indent=2, ensure_ascii=False))
            return 0
        if cmd == "run":
            out = run_proposal_cycle(cfg, use_llm=not args.no_llm, force=bool(args.force))
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        if cmd == "show":
            item = get_proposal(args.id, cfg)
            if item is None:
                print(json.dumps({"ok": False, "error": f"Proposal not found: {args.id}"}, indent=2))
                return 1
            print(json.dumps(item, indent=2, ensure_ascii=False))
            return 0
        if cmd == "verify":
            res = verify_proposal_in_sandbox(args.id, cfg)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("ok") else 1
    except KillSwitchActiveError as exc:
        print(json.dumps({"ok": False, "status": "stopped", "error": redact_text(str(exc))}, indent=2))
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

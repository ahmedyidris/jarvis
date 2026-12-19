"""Autonomous bounded task runner for Jarvis (jarvis/runner.py).

Pulls queued tasks from jarvis/queue.py (data/queue.json), breaks goals into
steps using GroqBrain (with offline safe fallback), and enforces strict guards:
- Allowed: read files (non-secret), write files inside ~/jarvis (excluding
  approvals/, .git/, STOP, .env*), and read-only shell commands.
- Refused & queued to approvals/pending/: anything that would post, send, spend,
  log in, install software, mutate outside ~/jarvis, or touch approvals/.
- Kill switch (~/jarvis/STOP) checked between every step.
- Hard limits: 20 steps/task, 3 attempts/task, 45 minutes wall clock/task.
- Every step logged to logs/runner/YYYY-MM-DD.log.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Callable

from jarvis import queue as task_queue
from jarvis.approvals import request_approval
from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, get_user_home, load_config
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    assert_not_stopped,
    is_stopped,
    redact_text,
    sanitize_record,
)

MAX_STEPS_PER_TASK = 20
MAX_ATTEMPTS_PER_TASK = 3
MAX_WALL_CLOCK_SECONDS = 45 * 60

_READ_ONLY_SHELL_BINS = frozenset(
    {
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "grep",
        "rg",
        "find",
        "stat",
        "du",
        "df",
        "pwd",
        "date",
        "uname",
        "uptime",
        "free",
        "ps",
        "which",
        "echo",
        "file",
        "sort",
        "uniq",
        "cut",
        "tr",
        "ffprobe",
    }
)
_READ_ONLY_GIT_SUBCOMMANDS = frozenset({"status", "log", "diff", "branch", "show"})
_SHELL_META_RE = re.compile(r"[|;&><`$]|\r|\n")
_FIND_UNSAFE_FLAGS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf"})

_FORBIDDEN_ACTION_WORDS = {
    "post": "post_public",
    "publish": "post_public",
    "tweet": "post_public",
    "upload": "post_public",
    "send": "send_message",
    "email": "send_message",
    "dm": "send_message",
    "message": "send_message",
    "spend": "spend_money",
    "pay": "spend_money",
    "buy": "spend_money",
    "purchase": "spend_money",
    "install": "spend_money",
    "login": "use_login",
    "signin": "use_login",
    "auth": "use_login",
    "approve": "use_login",
}


class ApprovalRequiredError(RuntimeError):
    """Raised when a step requires manual human approval before execution."""

    def __init__(self, message: str, pending_path: Path) -> None:
        super().__init__(message)
        self.pending_path = pending_path


def _today_str(now_dt: datetime | None = None) -> str:
    dt = now_dt or datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%d")


def get_runner_log_path(cfg: dict[str, Any] | None = None, *, date_str: str | None = None) -> Path:
    config = cfg or load_config()
    logs_dir = get_path(config, "logs_dir")
    runner_dir = logs_dir / "runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    return runner_dir / f"{date_str or _today_str()}.log"


def log_runner_step(
    cfg: dict[str, Any],
    *,
    task_id: str,
    step_num: int,
    status: str,
    action: str,
    detail: Any = None,
    emit_action: bool = True,
) -> Path:
    """Append a redacted step record to logs/runner/YYYY-MM-DD.log and actions.jsonl."""
    log_path = get_runner_log_path(cfg)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "step": step_num,
        "status": status,
        "action": redact_text(action),
        "detail": sanitize_record(detail),
    }
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if emit_action:
        risk = "risky" if status == "refused_needs_approval" else "safe_local"
        append_action(
            action=f"runner_{redact_text(action)}",
            risk_level=risk,
            status=status,
            detail={"task_id": task_id, "step": step_num, "detail": sanitize_record(detail)},
            cfg=cfg,
        )
    return log_path


def _task_text(task: dict[str, Any]) -> str:
    return str(task.get("text") or task.get("goal") or "").strip()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_sensitive_path(path: Path, cfg: dict[str, Any]) -> bool:
    resolved = path.resolve()
    name_lower = resolved.name.lower()
    if name_lower == ".env" or name_lower.startswith(".env.") or name_lower.endswith(".env"):
        return True
    user_home = get_user_home().resolve()
    home_ssh = user_home / ".ssh"
    home_aws = user_home / ".aws"
    env_file = get_path(cfg, "env_file").resolve()
    if resolved == env_file or _is_relative_to(resolved, env_file.parent):
        return True
    if _is_relative_to(resolved, home_ssh) or _is_relative_to(resolved, home_aws):
        return True
    return False


def _touches_approvals(raw_text: str, resolved_path: Path | None, cfg: dict[str, Any]) -> bool:
    jarvis_home = get_path(cfg, "jarvis_home").resolve()
    approvals_root = jarvis_home / "approvals"
    pending_dir = get_path(cfg, "approvals_pending_dir").resolve()
    approved_dir = get_path(cfg, "approvals_approved_dir").resolve()
    if resolved_path is not None:
        for protected in (approvals_root, pending_dir, approved_dir, (jarvis_home / "jarvis" / "approvals.py").resolve()):
            if resolved_path == protected or _is_relative_to(resolved_path, protected):
                return True
    lowered = (raw_text or "").lower()
    return bool(re.search(r"\bapprovals?\b", lowered))


USER_HOME_DEFAULT = os.path.expanduser("~")


def _expand_user_prefix(raw_text: str) -> tuple[str, bool]:
    """Expand a leading ~ or ~/ to home dir (POSIX-slash normalized for shlex compatibility)."""
    text = str(raw_text or "")
    raw_home = (
        os.environ.get("HOME", "").strip()
        or os.environ.get("USERPROFILE", "").strip()
        or str(get_user_home())
        or USER_HOME_DEFAULT
    )
    home_norm = Path(raw_home).as_posix().rstrip("/") or raw_home.rstrip("/\\")
    if text == "~":
        return home_norm, True
    if text.startswith("~/") or text.startswith("~\\"):
        return f"{home_norm}/{text[2:]}", True
    return text, False


def _resolve_target_path(raw_path: str, cfg: dict[str, Any]) -> Path:
    jarvis_home = get_path(cfg, "jarvis_home").resolve()
    expanded, _ = _expand_user_prefix(str(raw_path or "").strip())
    p = Path(expanded)
    if not p.is_absolute():
        p = jarvis_home / p
    return p.resolve()


def _detect_forbidden_intent(text: str) -> tuple[str, str] | None:
    lowered = (text or "").lower()
    for word, approval_type in _FORBIDDEN_ACTION_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\w*\b", lowered):
            return approval_type, f"Blocked forbidden keyword '{word}'"
    return None


def _looks_like_path_arg(token: str) -> bool:
    if not token or token == "-":
        return False
    if token.startswith("-"):
        return False
    return (
        token == "~"
        or token.startswith(("~/", "~\\", "/"))
        or token in {".", ".."}
        or "/" in token
        or "\\" in token
        or (len(token) >= 3 and token[1] == ":" and token[2] in ("/", "\\"))
        or ".." in Path(token).parts
    )


def validate_read_only_shell(command: str, cfg: dict[str, Any]) -> tuple[bool, list[str], str, str]:
    """Validate that `command` is strictly read-only, expands paths, and stays inside ~/jarvis."""
    raw = (command or "").strip()
    if not raw:
        return False, [], "Empty shell command", "use_login"
    if _SHELL_META_RE.search(raw):
        return False, [], "Shell metacharacters/pipelines/redirections are forbidden", "use_login"
    if _touches_approvals(raw, None, cfg):
        return False, [], "Shell command references approvals", "use_login"

    try:
        argv = shlex.split(raw)
    except ValueError as exc:
        return False, [], f"Invalid shell quoting: {exc}", "use_login"
    if not argv:
        return False, [], "Empty argv", "use_login"

    bin_expanded, bin_was_tilde = _expand_user_prefix(argv[0])
    if bin_was_tilde:
        argv[0] = bin_expanded
    bin_name = Path(argv[0]).name
    args_lower = [a.lower() for a in argv[1:]]

    if bin_name in {"pip", "pip3", "uv", "apt", "apt-get", "dpkg", "npm", "yarn", "pnpm"}:
        return False, [], f"Installing or managing software ({bin_name}) requires approval", "spend_money"
    if bin_name in {"curl", "wget", "gh", "ssh", "scp", "rsync", "sudo", "su"}:
        return False, [], f"Network/remote/privileged tool ({bin_name}) requires approval", "use_login"
    if bin_name in {"rm", "mv", "cp", "chmod", "chown", "mkdir", "rmdir", "touch", "tee", "ln", "dd", "sed"}:
        return False, [], f"Mutating command ({bin_name}) is not read-only", "use_login"

    if bin_name == "git":
        if len(argv) < 2 or argv[1] not in _READ_ONLY_GIT_SUBCOMMANDS:
            return False, [], f"Only read-only git subcommands {sorted(_READ_ONLY_GIT_SUBCOMMANDS)} are allowed", "use_login"
    elif bin_name not in _READ_ONLY_SHELL_BINS:
        return False, [], f"Command '{bin_name}' is not in the read-only allowlist", "use_login"

    if bin_name == "find" and any(flag in _FIND_UNSAFE_FLAGS for flag in args_lower):
        return False, [], "find with mutating flags is forbidden", "use_login"

    jarvis_home = get_path(cfg, "jarvis_home").resolve()
    clips_root = get_path(cfg, "clips_root").resolve()
    allowed_shell_roots = (jarvis_home, clips_root)

    def _in_shell_roots(candidate: Path) -> bool:
        return any(_is_relative_to(candidate, root) for root in allowed_shell_roots)

    normalized_argv = [argv[0]]
    for token in argv[1:]:
        if ".env" in token.lower() or ".ssh" in token.lower() or ".aws" in token.lower():
            return False, [], f"Access to sensitive path '{token}' is forbidden", "use_login"
        if "approvals" in token.lower():
            return False, [], "Access to approvals via shell is forbidden", "use_login"

        # Handle --opt=~/... or --opt=/... cleanly
        if token.startswith("--") and "=" in token:
            opt_name, opt_val = token.split("=", 1)
            expanded_val, was_tilde = _expand_user_prefix(opt_val)
            if was_tilde or _looks_like_path_arg(expanded_val):
                resolved_val = (
                    Path(expanded_val).resolve()
                    if Path(expanded_val).is_absolute()
                    else (jarvis_home / expanded_val).resolve()
                )
                if not _in_shell_roots(resolved_val):
                    return False, [], f"Path '{token}' resolves outside ~/jarvis and clips_root", "use_login"
                if _touches_approvals(expanded_val, resolved_val, cfg) or _is_sensitive_path(resolved_val, cfg):
                    return False, [], f"Protected path '{token}' is forbidden", "use_login"
                normalized_argv.append(f"{opt_name}={resolved_val}" if was_tilde else token)
            else:
                normalized_argv.append(token)
            continue

        expanded_tok, was_tilde = _expand_user_prefix(token)
        if was_tilde or _looks_like_path_arg(expanded_tok):
            resolved_tok = (
                Path(expanded_tok).resolve()
                if Path(expanded_tok).is_absolute()
                else (jarvis_home / expanded_tok).resolve()
            )
            if not _in_shell_roots(resolved_tok):
                return False, [], f"Path '{token}' resolves outside ~/jarvis and clips_root", "use_login"
            if _touches_approvals(expanded_tok, resolved_tok, cfg) or _is_sensitive_path(resolved_tok, cfg):
                return False, [], f"Protected path '{token}' is forbidden", "use_login"
            normalized_argv.append(str(resolved_tok) if was_tilde else token)
        else:
            normalized_argv.append(token)

    return True, normalized_argv, "ok", ""


def _queue_refusal(
    cfg: dict[str, Any],
    *,
    task: dict[str, Any],
    step_num: int,
    action_type: str,
    wanted: str,
    reason: str,
    step: dict[str, Any],
) -> Path:
    pending_path = request_approval(
        action_type=action_type,
        source="jarvis.runner",
        description=f"Runner refused step for task {task['id']}: {wanted}",
        payload={
            "task_id": task["id"],
            "goal": _task_text(task),
            "wanted_to_do": wanted,
            "why": reason,
            "step": sanitize_record(step),
        },
        cfg=cfg,
    )
    log_runner_step(
        cfg,
        task_id=task["id"],
        step_num=step_num,
        status="refused_needs_approval",
        action=wanted,
        detail={"reason": reason, "pending_approval": str(pending_path)},
        emit_action=False,
    )
    append_action(
        action="runner_refusal_queued",
        risk_level="risky",
        status="pending_approval",
        detail={"task_id": task["id"], "wanted": wanted, "pending": pending_path.name},
        cfg=cfg,
    )
    return pending_path


_LISTING_VERB_RE = re.compile(
    r"\b(?:what(?:'s|s|\s+is|\s+are)\s+in(?:side)?|list|show|count|display)\b",
    re.IGNORECASE,
)
_LISTING_PREP_RE = re.compile(
    r"\b(?:in|inside|within|under|from|of)\b",
    re.IGNORECASE,
)
_WRITE_OR_READ_FILE_INTENT_RE = re.compile(
    r"\b(?:read|summarize|summarise|parse|open|cat|record|write|save|create|append|edit)\b",
    re.IGNORECASE,
)
_WALK_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".aider.tags.cache.v4"})
_CONTAINER_FILLER = frozenset({"the", "a", "an", "folder", "folders", "directory", "directories", "dir", "dirs"})
_NON_FOLDER_PHRASE_RE = re.compile(
    r"\b(?:git\s+(?:commits?|logs?|status|branches?|diffs?)|recent\s+git\s+commits?)\b",
    re.IGNORECASE,
)
_NO_PREP_FILLER = _CONTAINER_FILLER | frozenset({"all", "every", "me", "please", "now", "currently", "what", "is", "are"})


def collect_workspace_dirs(jarvis_home: Path, *, max_depth: int = 3) -> list[Path]:
    """Walk jarvis_home up to max_depth subdirectories and collect all real directories."""
    root = jarvis_home.resolve()
    if not root.is_dir():
        return []
    found: list[Path] = []

    def _walk(current: Path, depth: int) -> None:
        if depth >= max_depth:
            return
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in children:
            if child.name in _WALK_SKIP_DIRS or child.name.startswith("."):
                continue
            if not child.is_dir():
                continue
            try:
                resolved = child.resolve()
            except OSError:
                continue
            if not _is_relative_to(resolved, root):
                continue
            found.append(resolved)
            _walk(resolved, depth + 1)

    _walk(root, 0)
    return found


def extract_listing_folder_query(goal: str) -> str | None:
    """Return folder query string if goal expresses a folder listing intent, else None."""
    text = (goal or "").strip()
    if not text:
        return None
    if _detect_forbidden_intent(text) is not None:
        return None
    if _WRITE_OR_READ_FILE_INTENT_RE.search(text):
        return None
    if _EXPLICIT_FILE_EXT_RE.search(text):
        return None

    verb_match = _LISTING_VERB_RE.search(text)
    if not verb_match:
        return None

    tail = text[verb_match.end() :].strip()
    if not tail:
        return None

    prep_match = _LISTING_PREP_RE.search(tail)
    if prep_match:
        candidate_slice = tail[prep_match.end() :].strip()
        skip_words = _CONTAINER_FILLER
    else:
        candidate_slice = tail
        skip_words = _NO_PREP_FILLER

    raw_tokens = [tok.strip(".,?!:;\"'`()[]{}") for tok in candidate_slice.split()]
    tokens = [tok for tok in raw_tokens if tok and tok.lower() not in skip_words]
    if not tokens:
        return None

    if _NON_FOLDER_PHRASE_RE.search(text):
        return None
    folder_ref = tokens[0]
    if folder_ref.lower() in {"everything", "anything", "something"}:
        return None
    if folder_ref.startswith("~/jarvis/"):
        folder_ref = folder_ref[len("~/jarvis/") :]
    elif folder_ref.startswith("~/jarvis-clips/"):
        folder_ref = "jarvis-clips/" + folder_ref[len("~/jarvis-clips/") :]
    return folder_ref.rstrip("/") or folder_ref


def _goal_mentions_clips(goal: str) -> bool:
    return bool(re.search(r"\bclips?\b", goal or "", re.IGNORECASE))


def _format_candidate_labels(
    items: list[tuple[str, Path, Path]],
    *,
    jarvis_home: Path,
) -> list[str]:
    roots_present = {rk for rk, _, _ in items}
    if roots_present <= {"jarvis_home"}:
        return sorted(d.relative_to(jarvis_home).as_posix() for _, _, d in items)
    return sorted(str(d) for _, _, d in items)


def resolve_listing_folder(
    goal: str,
    cfg: dict[str, Any] | None = None,
    *,
    max_depth: int = 3,
) -> dict[str, Any] | None:
    """Match a listing goal's folder word against real directories up to depth 3 across jarvis_home and clips_root.

    Returns None when the goal is not a listing intent. Otherwise returns a structured dict:
      - ok: True iff resolved cleanly to a single directory
      - query: extracted folder token
      - matched_root: 'jarvis_home' or 'clips_root' (when ok=True)
      - matched_path: resolved Path (when ok=True)
      - matched_rel: relative path string (when ok=True)
      - candidates: list of matching/available candidate directory strings
      - error: clear failure message naming real candidates (when ok=False)
    """
    query = extract_listing_folder_query(goal)
    if query is None:
        return None

    config = cfg or load_config()
    jarvis_home = get_path(config, "jarvis_home").resolve()
    clips_root = get_path(config, "clips_root").resolve()

    if ".." in query or query.startswith(("/", "~")):
        return {
            "ok": False,
            "query": query,
            "matched_root": None,
            "matched_path": None,
            "matched_rel": None,
            "candidates": [],
            "error": f"Folder '{query}' is outside ~/jarvis and clips_root and cannot be listed.",
            "outside_or_protected": True,
        }

    # Walk both roots up to depth 3; deduplicate so nested clip dirs under a temp home belong solely to clips_root.
    entries_by_path: dict[Path, tuple[str, Path, Path]] = {}
    for d in collect_workspace_dirs(jarvis_home, max_depth=max_depth):
        entries_by_path[d] = ("jarvis_home", jarvis_home, d)
    if clips_root != jarvis_home:
        for d in collect_workspace_dirs(clips_root, max_depth=max_depth):
            entries_by_path[d] = ("clips_root", clips_root, d)
    all_entries = list(entries_by_path.values())

    q_norm = query.strip().strip("/").lower()
    if "/" in q_norm:
        matches: list[tuple[str, Path, Path]] = []
        for rk, rpath, d in all_entries:
            rel_lower = d.relative_to(rpath).as_posix().lower()
            root_prefixed = f"{rpath.name}/{rel_lower}".lower()
            if (
                rel_lower == q_norm
                or rel_lower.endswith("/" + q_norm)
                or root_prefixed == q_norm
                or root_prefixed.endswith("/" + q_norm)
            ):
                matches.append((rk, rpath, d))
    else:
        matches = [(rk, rpath, d) for rk, rpath, d in all_entries if d.name.lower() == q_norm]

    # Disambiguate "drafts" (or another folder) across roots only when the request mentions clips and clips_root has 1 match.
    if len(matches) > 1 and _goal_mentions_clips(goal):
        clips_matches = [m for m in matches if m[0] == "clips_root"]
        if len(clips_matches) == 1:
            matches = clips_matches

    if len(matches) == 1:
        chosen_root_key, chosen_root, chosen_dir = matches[0]
        inner_rel = chosen_dir.relative_to(chosen_root).as_posix()
        rel_label = inner_rel if chosen_root_key == "jarvis_home" else f"{chosen_root.name}/{inner_rel}"
        return {
            "ok": True,
            "query": query,
            "matched_root": chosen_root_key,
            "matched_path": chosen_dir,
            "matched_rel": rel_label,
            "candidates": [rel_label],
            "error": None,
        }

    if len(matches) > 1:
        conflict_labels = _format_candidate_labels(matches, jarvis_home=jarvis_home)
        return {
            "ok": False,
            "query": query,
            "matched_root": None,
            "matched_path": None,
            "matched_rel": None,
            "candidates": conflict_labels,
            "error": f"Ambiguous folder '{query}' matched multiple directories: {', '.join(conflict_labels)}",
        }

    all_labels = sorted(
        _format_candidate_labels(all_entries, jarvis_home=jarvis_home),
        key=lambda item: (item.count("/"), item.lower()),
    )
    return {
        "ok": False,
        "query": query,
        "matched_root": None,
        "matched_path": None,
        "matched_rel": None,
        "candidates": all_labels,
        "error": (
            f"Folder '{query}' did not match any directory under {jarvis_home} or {clips_root}; "
            f"real directories: {', '.join(all_labels) if all_labels else '(none)'}"
        ),
    }


def run_deterministic_listing(
    task: dict[str, Any],
    cfg: dict[str, Any],
    *,
    subprocess_run: Callable[..., Any] = subprocess.run,
    max_depth: int = 3,
) -> dict[str, Any] | None:
    """Deterministic folder-listing handler executed before plan_task_steps(); never calls a model.

    Returns None when the task goal is not a listing intent.
    """
    task_text = _task_text(task)
    resolution = resolve_listing_folder(task_text, cfg, max_depth=max_depth)
    if resolution is None:
        return None

    task_id = task["id"]
    if not resolution["ok"]:
        reason = str(resolution["error"] or f"Could not resolve listing folder for '{task_text}'")
        if resolution.get("outside_or_protected"):
            pending = _queue_refusal(
                cfg,
                task=task,
                step_num=1,
                action_type="use_login",
                wanted=f"shell ls outside ~/jarvis: {resolution['query']}",
                reason=reason,
                step={"action": "shell", "command": f"ls -la {resolution['query']}"},
            )
            task_queue.fail(
                task_id,
                {"source": "deterministic:listing", "error": reason, "pending_approval": str(pending)},
                status="waiting_approval",
                cfg=cfg,
            )
            return {
                "ok": False,
                "status": "waiting_approval",
                "task_id": task_id,
                "source": "deterministic:listing",
                "error": reason,
                "pending_approval": str(pending),
            }

        fail_summary = {
            "source": "deterministic:listing",
            "reason": reason,
            "error": reason,
            "candidates": resolution.get("candidates", []),
            "steps_executed": 0,
            "results": [],
        }
        task_queue.fail(task_id, fail_summary, cfg=cfg)
        log_runner_step(
            cfg,
            task_id=task_id,
            step_num=0,
            status="failed",
            action="deterministic_listing",
            detail=fail_summary,
        )
        return {"ok": False, "status": "failed", "task_id": task_id, **fail_summary}

    rel_folder = str(resolution["matched_rel"])
    matched_root = str(resolution.get("matched_root") or "jarvis_home")
    target_dir: Path = resolution["matched_path"]
    cmd_target = rel_folder if matched_root == "jarvis_home" else str(target_dir)
    steps = [
        {
            "action": "shell",
            "command": f"ls -la {shlex.quote(cmd_target)}",
            "why": f"Deterministic listing of {rel_folder}",
        }
    ]
    # Hard invariant inside the handler: never construct read_file or write_file steps.
    for s in steps:
        act = str(s.get("action") or "").strip().lower()
        if act in ("read_file", "write_file") or act != "shell":
            raise AssertionError(f"Deterministic listing handler must only create shell steps, got {act!r}")

    log_runner_step(
        cfg,
        task_id=task_id,
        step_num=0,
        status="planned",
        action="deterministic:listing",
        detail={
            "resolved_root": matched_root,
            "resolved_folder": rel_folder,
            "resolved_path": str(target_dir),
            "planned_steps": len(steps),
        },
    )
    step_res = execute_runner_step(steps[0], task, 1, cfg, subprocess_run=subprocess_run)
    results = [step_res]
    if not step_res.get("ok"):
        reason = str(step_res.get("error") or step_res.get("stderr") or f"Failed to list {rel_folder}")
        fail_summary = {
            "source": "deterministic:listing",
            "resolved_root": matched_root,
            "resolved_folder": rel_folder,
            "reason": reason,
            "error": reason,
            "steps_executed": 1,
            "results": results,
        }
        task_queue.fail(task_id, fail_summary, cfg=cfg)
        log_runner_step(
            cfg,
            task_id=task_id,
            step_num=1,
            status="failed",
            action="task_failed",
            detail=fail_summary,
        )
        return {"ok": False, "status": "failed", "task_id": task_id, **fail_summary}

    listing_output = str(step_res.get("stdout") or "")
    out_summary = {
        "source": "deterministic:listing",
        "resolved_root": matched_root,
        "resolved_folder": rel_folder,
        "resolved_path": str(target_dir),
        "output": listing_output,
        "steps_executed": 1,
        "results": results,
    }
    task_queue.complete(task_id, out_summary, cfg=cfg)
    log_runner_step(
        cfg,
        task_id=task_id,
        step_num=1,
        status="completed",
        action="task_done",
        detail=out_summary,
    )
    return {"ok": True, "status": "completed", "task_id": task_id, **out_summary}


def _fallback_plan(goal: str, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    forbidden = _detect_forbidden_intent(goal)
    if forbidden is not None:
        _, why = forbidden
        word = goal.strip().split()[0].lower() if goal.strip() else "forbidden"
        return [
            {
                "action": "refuse_or_approve",
                "target": goal,
                "why": f"{why}; goal requested: {goal}",
                "command": goal,
                "verb": word,
            }
        ]
    if _is_folder_listing_goal(goal):
        folder = _infer_listing_folder(goal, cfg)
        return [
            {
                "action": "shell",
                "command": f"ls -la {folder}",
                "why": f"Inspect {folder} contents safely via read-only shell listing",
            }
        ]
    return [
        {"action": "shell", "command": "ls -la data", "why": "Inspect data directory safely"},
        {
            "action": "write_file",
            "path": "data/drafts/runner_note.md",
            "content": f"# Autonomous Note\n\nGoal: {goal}\nStatus: prepared locally in offline mode.\n",
            "why": "Record safe local draft note inside ~/jarvis",
        },
    ]


_FOLDER_LISTING_RE = re.compile(
    r"\b(?:list|count|how\s+many|show\s+(?:me\s+)?(?:what(?:'s|\s+is)\s+in|files\s+in|clips\s+in|contents\s+of|what\s+is\s+inside))\b"
)
_EXPLICIT_FILE_EXT_RE = re.compile(
    r"[\w./-]+\.(?:txt|md|log|json|jsonl|py|csv|yaml|yml|db|sh)\b"
)
_READ_FILE_VERB_RE = re.compile(r"\b(?:read|summarize|parse|open|cat)\b")


def _is_folder_listing_goal(goal: str) -> bool:
    """Return True when goal asks to list, count, or show what is in a folder."""
    lowered = (goal or "").strip().lower()
    if not lowered or _detect_forbidden_intent(lowered) is not None:
        return False
    if not _FOLDER_LISTING_RE.search(lowered):
        return False
    if _EXPLICIT_FILE_EXT_RE.search(lowered) or _READ_FILE_VERB_RE.search(lowered):
        return False
    return True


def _infer_listing_folder(goal: str, cfg: dict[str, Any] | None = None) -> str:
    """Infer a safe relative folder inside ~/jarvis for a listing/counting goal."""
    text = (goal or "").strip()
    jarvis_home = get_path(cfg, "jarvis_home").resolve() if cfg is not None else None
    candidates: list[str] = []

    prep = re.search(
        r"\b(?:in|inside|within|under|from|of)\s+(?:the\s+)?([~./\w-]+(?:/[~./\w-]+)*)",
        text,
        re.IGNORECASE,
    )
    if prep:
        tok = prep.group(1).strip().rstrip("/.,?!:;\"'")
        if tok.lower() not in {"the", "folder", "directory", "dir", "jarvis"}:
            candidates.append(tok)

    for known in ("data/drafts", "data/memory", "data/audio", "drafts", "logs", "data", "skills"):
        if re.search(rf"\b{re.escape(known)}\b", text.lower()):
            candidates.append(known)

    for cand in candidates:
        clean = cand
        if clean.startswith("~/jarvis/"):
            clean = clean[len("~/jarvis/") :]
        elif clean == "~/jarvis":
            clean = "."
        if ".." in clean or clean.startswith(("/", "~")):
            continue
        if jarvis_home is not None:
            resolved = (jarvis_home / clean).resolve()
            if _is_relative_to(resolved, jarvis_home) and resolved.is_dir():
                return clean
        else:
            return clean
    if candidates:
        first = candidates[0]
        if first.startswith("~/jarvis/"):
            first = first[len("~/jarvis/") :]
        if ".." not in first and not first.startswith(("/", "~")):
            return first
    return "."


def _sanitize_listing_steps(goal: str, steps: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Enforce folder-listing rule: never emit read_file; ensure step 1 is a read-only shell listing."""
    if not _is_folder_listing_goal(goal):
        return steps
    filtered = [s for s in steps if str(s.get("action") or "").strip().lower() != "read_file"]
    if not filtered or str(filtered[0].get("action") or "").strip().lower() != "shell":
        folder = _infer_listing_folder(goal, cfg)
        list_step = {
            "action": "shell",
            "command": f"ls -la {folder}",
            "why": f"List contents of {folder} via read-only shell before any follow-up",
        }
        return [list_step, *filtered]
    return filtered


def _iter_dir_entries(directory: Path) -> list[str]:
    """List direct child names cleanly (dirs end with '/'), skipping hidden/VCS/cache noise."""
    skip_names = {".git", "__pycache__", ".pytest_cache", ".aider.tags.cache.v4"}
    entries: list[str] = []
    for child in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if child.name in skip_names or child.name.startswith(".aider") or child.name.startswith(".env"):
            continue
        entries.append(f"{child.name}/" if child.is_dir() else child.name)
    return entries


def build_context(cfg: dict[str, Any] | None = None, *, max_lines: int = 60) -> str:
    """Build a compact workspace path listing (names only, ~ expanded, capped at max_lines)."""
    if cfg is not None:
        raw_home = str(get_path(cfg, "jarvis_home"))
    else:
        raw_home = "~/jarvis"
    expanded_home, _ = _expand_user_prefix(raw_home)
    home_root = Path(expanded_home).resolve()
    data_dir = (home_root / "data").resolve()
    drafts_dir = (home_root / "drafts").resolve()

    lines: list[str] = [f"{home_root}:"]
    if home_root.is_dir():
        for name in _iter_dir_entries(home_root):
            lines.append(f"  {home_root / name.rstrip('/')}{'/' if name.endswith('/') else ''}")
    else:
        lines.append("  (missing)")

    data_subdirs: list[Path] = []
    lines.append(f"{data_dir}:")
    if data_dir.is_dir():
        for name in _iter_dir_entries(data_dir):
            child = data_dir / name.rstrip("/")
            lines.append(f"  {child}{'/' if name.endswith('/') else ''}")
            if child.is_dir():
                data_subdirs.append(child)
    else:
        lines.append("  (missing)")

    if drafts_dir.is_dir():
        lines.append(f"{drafts_dir}:")
        draft_entries = _iter_dir_entries(drafts_dir)
        if draft_entries:
            for name in draft_entries:
                lines.append(f"  {drafts_dir / name.rstrip('/')}{'/' if name.endswith('/') else ''}")
        else:
            lines.append("  (empty)")

    # Put data/audio last so WAV recordings do not crowd out data/drafts or data/memory files.
    data_subdirs.sort(key=lambda p: (p.name == "audio", p.name.lower()))
    for subdir in data_subdirs:
        lines.append(f"{subdir}:")
        for subname in _iter_dir_entries(subdir):
            sub = subdir / subname.rstrip("/")
            lines.append(f"  {sub}{'/' if subname.endswith('/') else ''}")

    if len(lines) > max_lines:
        return "\n".join(lines[: max(1, max_lines - 1)] + ["[truncated]"])
    return "\n".join(lines)


def plan_task_steps(task: dict[str, Any], cfg: dict[str, Any], brain: GroqBrain | None = None) -> tuple[list[dict[str, Any]], str]:
    """Use GroqBrain to break a task goal into concrete steps (or safe offline fallback)."""
    client = brain or GroqBrain(cfg)
    workspace_context = build_context(cfg)
    system_prompt = (
        "You are Jarvis autonomous task planner on a Linux Chromebook.\n"
        "Break the goal into concrete JSON steps inside key 'steps'.\n"
        "Allowed actions ONLY: read_file (path), write_file (path, content) strictly inside ~/jarvis, "
        "and shell (read-only single command without pipes/chaining).\n"
        "Listing rule: if the goal is to list, count or show what is in a folder, step 1 MUST be a read-only "
        "shell listing of that folder and the plan is built from its output, NEVER a read_file of a file inside it.\n"
        "Context rule: you may only use file paths that appear in CONTEXT. Never invent filenames inside a folder "
        "you can see (such as logs/operations.log or data/drafts/README.txt). "
        "Read-only shell steps alone are valid for listing, counting or folder inspection.\n"
        "Never exceed 20 steps. Return valid JSON: {\"summary\": str, \"steps\": [{\"action\": str, ...}]}"
    )
    task_text = _task_text(task)
    user_prompt = f"Task ID: {task['id']}\nGoal: {task_text}\n\nCONTEXT\n{workspace_context}"
    res = client.ask_json(system_prompt, user_prompt, max_tokens=900)
    if res.ok and isinstance(res.parsed_json, dict) and isinstance(res.parsed_json.get("steps"), list):
        steps = [s for s in res.parsed_json["steps"] if isinstance(s, dict)]
        if steps:
            sanitized = _sanitize_listing_steps(task_text, steps, cfg)
            provider_tag = res.provider if isinstance(getattr(res, "provider", None), str) and res.provider else "groq"
            return sanitized, f"{provider_tag}:{res.model}"
    return _fallback_plan(task_text, cfg=cfg), "offline_fallback"


def preflight_file_step(
    action: str,
    raw_path: str,
    step: dict[str, Any],
    task: dict[str, Any],
    step_num: int,
    cfg: dict[str, Any],
) -> tuple[Path, dict[str, Any] | None]:
    """Preflight path expansion, containment, protection, and existence checks for read/write steps."""
    why = str(step.get("why") or step.get("reason") or _task_text(task) or "").strip()
    if not raw_path:
        raise ValueError(f"{action} step missing 'path'")

    jarvis_home = get_path(cfg, "jarvis_home").resolve()
    target = _resolve_target_path(raw_path, cfg)

    if not _is_relative_to(target, jarvis_home):
        pending = _queue_refusal(
            cfg,
            task=task,
            step_num=step_num,
            action_type="use_login",
            wanted=f"{action} outside ~/jarvis: {raw_path}",
            reason=f"Runner may only {action.replace('_', ' ')} inside ~/jarvis ({why})",
            step=step,
        )
        raise ApprovalRequiredError(f"Refused {action} outside ~/jarvis: {raw_path}", pending)

    if (
        _touches_approvals(raw_path, target, cfg)
        or _is_sensitive_path(target, cfg)
        or (
            action == "write_file"
            and (
                _is_relative_to(target, jarvis_home / ".git")
                or target == get_path(cfg, "stop_file").resolve()
            )
        )
    ):
        pending = _queue_refusal(
            cfg,
            task=task,
            step_num=step_num,
            action_type="use_login",
            wanted=f"{action} protected path: {raw_path}",
            reason=f"Cannot touch approvals, STOP switch, .git, or secrets ({why})",
            step=step,
        )
        raise ApprovalRequiredError(f"Refused {action} on protected path {raw_path}", pending)

    if action == "read_file" and not target.is_file():
        skipped = {
            "ok": False,
            "skipped": True,
            "status": "skipped",
            "action": "read_file",
            "path": str(target),
            "requested_path": raw_path,
            "reason": "path not in context / does not exist",
        }
        log_runner_step(cfg, task_id=task["id"], step_num=step_num, status="skipped", action="read_file", detail=skipped)
        return target, skipped

    return target, None


def execute_runner_step(
    step: dict[str, Any],
    task: dict[str, Any],
    step_num: int,
    cfg: dict[str, Any],
    *,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Validate and execute one step cleanly, or refuse + queue pending approval."""
    action = str(step.get("action") or "").strip().lower()
    why = str(step.get("why") or step.get("reason") or _task_text(task) or "").strip()

    # Catch explicitly named risky actions upfront
    for key, approval_type in _FORBIDDEN_ACTION_WORDS.items():
        if key in action:
            wanted = f"{action}: {step.get('target') or step.get('command') or why}"
            pending = _queue_refusal(
                cfg,
                task=task,
                step_num=step_num,
                action_type=approval_type,
                wanted=wanted,
                reason=f"Action '{action}' is forbidden for autonomous runner ({why})",
                step=step,
            )
            raise ApprovalRequiredError(f"Approval required for '{action}'", pending)

    if action == "read_file":
        raw_path = str(step.get("path") or "")
        target, skipped_out = preflight_file_step("read_file", raw_path, step, task, step_num, cfg)
        if skipped_out is not None:
            return skipped_out
        content = redact_text(target.read_text(encoding="utf-8", errors="replace")[:8000])
        out = {"ok": True, "action": "read_file", "path": str(target), "chars": len(content), "preview": content[:300]}
        log_runner_step(cfg, task_id=task["id"], step_num=step_num, status="ok", action="read_file", detail=out)
        return out

    if action == "write_file":
        raw_path = str(step.get("path") or "")
        target, _ = preflight_file_step("write_file", raw_path, step, task, step_num, cfg)

        content = str(step.get("content") or "")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        out = {"ok": True, "action": "write_file", "path": str(target), "bytes": len(content.encode("utf-8"))}
        log_runner_step(cfg, task_id=task["id"], step_num=step_num, status="ok", action="write_file", detail=out)
        return out

    if action == "shell":
        cmd = str(step.get("command") or "")
        allowed, argv, reason, approval_type = validate_read_only_shell(cmd, cfg)
        if not allowed:
            pending = _queue_refusal(
                cfg,
                task=task,
                step_num=step_num,
                action_type=approval_type or "use_login",
                wanted=f"shell: {cmd}",
                reason=f"{reason} ({why})",
                step=step,
            )
            raise ApprovalRequiredError(f"Refused shell command: {reason}", pending)

        jarvis_home = get_path(cfg, "jarvis_home").resolve()
        jarvis_home.mkdir(parents=True, exist_ok=True)
        bin_base = Path(argv[0]).name.lower()
        if (
            os.name == "nt"
            and subprocess_run is subprocess.run
            and shutil.which(argv[0]) is None
            and bin_base in ("echo", "ls")
        ):
            if bin_base == "echo":
                proc = subprocess.CompletedProcess(argv, 0, " ".join(argv[1:]) + "\n", "")
            else:
                targets = [a for a in argv[1:] if not a.startswith("-")] or ["."]
                out_chunks: list[str] = []
                err_chunks: list[str] = []
                rc = 0
                for raw_t in targets:
                    tpath = Path(raw_t)
                    if not tpath.is_absolute():
                        tpath = jarvis_home / tpath
                    if not tpath.exists():
                        rc = 2
                        err_chunks.append(f"ls: cannot access '{raw_t}': No such file or directory")
                    elif tpath.is_dir():
                        names = sorted(p.name for p in tpath.iterdir())
                        out_chunks.append("\n".join(names))
                    else:
                        out_chunks.append(tpath.name)
                proc = subprocess.CompletedProcess(
                    argv,
                    rc,
                    "\n".join(c for c in out_chunks if c) + ("\n" if out_chunks else ""),
                    "\n".join(err_chunks) + ("\n" if err_chunks else ""),
                )
        else:
            proc = subprocess_run(
                argv,
                shell=False,
                cwd=str(jarvis_home),
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        stderr_txt = redact_text((proc.stderr or "")[:500])
        stdout_txt = redact_text((proc.stdout or "")[:2000])
        out: dict[str, Any] = {
            "ok": proc.returncode == 0,
            "action": "shell",
            "returncode": proc.returncode,
            "stdout": stdout_txt,
            "stderr": stderr_txt,
        }
        if proc.returncode != 0:
            err_msg = stderr_txt.strip() or stdout_txt.strip() or f"{argv[0]} exited with code {proc.returncode}"
            out["error"] = err_msg
            log_runner_step(cfg, task_id=task["id"], step_num=step_num, status="failed", action=f"shell {argv[0]}", detail=out)
        else:
            log_runner_step(cfg, task_id=task["id"], step_num=step_num, status="ok", action=f"shell {argv[0]}", detail=out)
        return out

    # Unknown or unsupported action -> queue approval cleanly instead of executing blindly
    pending = _queue_refusal(
        cfg,
        task=task,
        step_num=step_num,
        action_type="use_login",
        wanted=f"unknown action '{action}': {why}",
        reason=f"Action '{action}' is not in the runner whitelist ({why})",
        step=step,
    )
    raise ApprovalRequiredError(f"Unsupported runner action '{action}'", pending)


def run_task(
    task: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    *,
    brain: GroqBrain | None = None,
    max_steps: int = MAX_STEPS_PER_TASK,
    max_attempts: int = MAX_ATTEMPTS_PER_TASK,
    max_wall_seconds: float = MAX_WALL_CLOCK_SECONDS,
    now_fn: Callable[[], float] = time.monotonic,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Execute one claimed task cleanly under STOP, step, attempt, and wall-clock caps."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    task_id = task["id"]
    start_ts = now_fn()

    if int(task.get("attempts", 1)) > max_attempts:
        msg = f"Attempt limit ({max_attempts}) exceeded before execution"
        log_runner_step(cfg=config, task_id=task_id, step_num=0, status="failed", action="attempt_limit", detail=msg)
        task_queue.fail(task_id, {"error": msg}, cfg=config)
        return {"ok": False, "status": "failed", "task_id": task_id, "error": msg}

    last_error = ""
    current_attempt = int(task.get("attempts", 1))
    while True:
        try:
            assert_not_stopped(config, f"runner task {task_id}")
            ckpt = task.get("checkpoint")
            if isinstance(ckpt, dict) and ckpt.get("kind") == "campaign_run":
                from jarvis.campaign import resume_campaign_queue_task

                return resume_campaign_queue_task(task, config)
            deterministic_res = run_deterministic_listing(task, config, subprocess_run=subprocess_run)
            if deterministic_res is not None:
                return deterministic_res
            if (
                isinstance(ckpt, dict)
                and isinstance(ckpt.get("planned_steps"), list)
                and ckpt.get("planned_steps")
                and isinstance(ckpt.get("completed_steps"), list)
            ):
                steps = list(ckpt["planned_steps"])
                source = str(ckpt.get("source") or "resumed_checkpoint")
                results = list(ckpt["completed_steps"])
                start_idx = len(results)
            else:
                steps, source = plan_task_steps(task, config, brain=brain)
                results = []
                start_idx = 0
                log_runner_step(
                    config,
                    task_id=task_id,
                    step_num=0,
                    status="planned",
                    action=source,
                    detail={"planned_steps": len(steps), "attempt": current_attempt},
                )

            for idx in range(start_idx, len(steps)):
                step = steps[idx]
                if is_stopped(config):
                    msg = "Kill switch STOP detected between steps"
                    log_runner_step(config, task_id=task_id, step_num=idx + 1, status="stopped", action="stop_switch", detail=msg)
                    task_queue.fail(task_id, {"error": msg, "steps_executed": len(results)}, cfg=config)
                    raise KillSwitchActiveError(msg)

                if (now_fn() - start_ts) >= max_wall_seconds:
                    msg = f"Wall-clock timeout ({int(max_wall_seconds)}s) reached"
                    log_runner_step(config, task_id=task_id, step_num=idx + 1, status="failed", action="wall_timeout", detail=msg)
                    task_queue.fail(task_id, {"error": msg, "steps_executed": len(results)}, cfg=config)
                    return {"ok": False, "status": "failed", "task_id": task_id, "error": msg, "steps_executed": len(results)}

                if idx >= max_steps:
                    msg = f"Hard step limit ({max_steps}) reached"
                    log_runner_step(config, task_id=task_id, step_num=idx + 1, status="failed", action="step_limit", detail=msg)
                    task_queue.fail(task_id, {"error": msg, "steps_executed": len(results)}, cfg=config)
                    return {"ok": False, "status": "failed", "task_id": task_id, "error": msg, "steps_executed": len(results)}

                step_res = execute_runner_step(step, task, idx + 1, config, subprocess_run=subprocess_run)
                results.append(step_res)
                task_queue.update_progress(
                    task_id,
                    {"source": source, "planned_steps": steps, "completed_steps": results},
                    cfg=config,
                )

            successful_steps = [r for r in results if r.get("ok")]
            skipped_steps = [r for r in results if r.get("skipped")]
            failed_steps = [r for r in results if not r.get("ok")]
            all_skipped_missing = bool(results) and all(
                r.get("skipped") and r.get("reason") == "path not in context / does not exist"
                for r in results
            )
            last_error_reason = ""
            for r in reversed(failed_steps):
                if r.get("skipped") and any(not x.get("skipped") for x in failed_steps):
                    continue
                cand = str(r.get("error") or r.get("reason") or r.get("stderr") or "").strip()
                if cand:
                    last_error_reason = cand
                    break

            if all_skipped_missing or not successful_steps:
                reason = (
                    "planned paths do not exist"
                    if all_skipped_missing
                    else (last_error_reason or "No step produced any output")
                )
                fail_summary: dict[str, Any] = {
                    "source": source,
                    "reason": reason,
                    "error": reason,
                    "steps_executed": len(results),
                    "results": results,
                }
                if skipped_steps:
                    fail_summary["skipped_paths"] = [
                        str(r.get("requested_path") or r.get("path") or "unknown")
                        for r in skipped_steps
                    ]
                task_queue.fail(task_id, fail_summary, cfg=config)
                log_runner_step(
                    config,
                    task_id=task_id,
                    step_num=len(results),
                    status="failed",
                    action="task_failed",
                    detail=fail_summary,
                )
                return {"ok": False, "status": "failed", "task_id": task_id, **fail_summary}

            out_summary: dict[str, Any] = {
                "source": source,
                "steps_executed": len(results),
                "results": results,
            }
            if skipped_steps:
                skipped_names = [
                    str(r.get("requested_path") or r.get("path") or r.get("action") or "unknown")
                    for r in skipped_steps
                ]
                out_summary["skipped_steps"] = [
                    {
                        "action": r.get("action"),
                        "path": r.get("path"),
                        "requested_path": r.get("requested_path"),
                        "reason": r.get("reason"),
                    }
                    for r in skipped_steps
                ]
                out_summary["skipped_paths"] = skipped_names
                out_summary["note"] = f"Completed with skipped steps: {', '.join(skipped_names)}"
            task_queue.complete(task_id, out_summary, cfg=config)
            try:
                from jarvis.resilience import record_last_run

                record_last_run(config, source=f"runner:{task_id}")
            except Exception:
                pass
            log_runner_step(config, task_id=task_id, step_num=len(results), status="completed", action="task_done", detail=out_summary)
            return {"ok": True, "status": "completed", "task_id": task_id, **out_summary}

        except ApprovalRequiredError as exc:
            err = str(exc)
            task_queue.fail(
                task_id,
                {"error": err, "pending_approval": str(exc.pending_path)},
                status="waiting_approval",
                cfg=config,
            )
            return {
                "ok": False,
                "status": "waiting_approval",
                "task_id": task_id,
                "error": err,
                "pending_approval": str(exc.pending_path),
            }
        except KillSwitchActiveError:
            raise
        except Exception as exc:
            last_error = str(exc)
            log_runner_step(
                config,
                task_id=task_id,
                step_num=0,
                status="attempt_error",
                action="retry_check",
                detail={"attempt": current_attempt, "error": last_error},
            )
            if current_attempt < max_attempts and not is_stopped(config):
                updated = task_queue.increment_attempt(task_id, max_attempts=max_attempts, cfg=config)
                current_attempt = int(updated["attempts"])
                continue
            task_queue.fail(task_id, {"error": last_error, "attempts": current_attempt}, cfg=config)
            return {"ok": False, "status": "failed", "task_id": task_id, "error": last_error, "attempts": current_attempt}


def _resolve_tasks_db_path(cfg: dict[str, Any], db_path: Path | str | None = None) -> Path:
    """Resolve the TaskStateMachine SQLite database path under the active Jarvis workspace."""
    if db_path is not None:
        return Path(db_path)
    try:
        return get_path(cfg, "data_dir") / "tasks.db"
    except Exception:
        home = Path((cfg.get("paths") or {}).get("jarvis_home") or ".")
        return home / "data" / "tasks.db"


def _has_db_work(cfg: dict[str, Any], db_path: Path | str | None = None) -> bool:
    """Return True if tasks.db exists and has a queued, planning, or acting task."""
    from jarvis.statemachine import TaskStateMachine

    resolved_db = _resolve_tasks_db_path(cfg, db_path)
    if not resolved_db.exists():
        return False
    try:
        return TaskStateMachine(resolved_db).next_resumable_or_queued() is not None
    except Exception:
        return False


def _run_task_cycle(cfg: dict[str, Any], *, brain: GroqBrain | None = None) -> dict[str, Any] | None:
    """Check STOP and RAM headroom, run tasks.db cycle when work exists, else fall back to queue.json."""
    assert_not_stopped(cfg, "runner task cycle")
    try:
        from jarvis.safety import check_ram_headroom

        ok_ram, _ = check_ram_headroom(cfg)
        if not ok_ram:
            return None
    except Exception:
        pass

    if _has_db_work(cfg):
        return run_db_task_cycle(cfg)
    return run_once(cfg)


def run_once(cfg: dict[str, Any] | None = None, *, brain: GroqBrain | None = None) -> dict[str, Any] | None:
    """Claim and run at most one queued task."""
    config = cfg or load_config()
    assert_not_stopped(config, "runner poll")
    task = task_queue.next(max_attempts=MAX_ATTEMPTS_PER_TASK, cfg=config)
    if task is None:
        return None
    return run_task(task, config, brain=brain)


def _newest_py_mtime(repo_root: Path) -> float:
    """Return newest st_mtime among Python files in repo_root and repo_root/jarvis."""
    pkg = repo_root / "jarvis"
    files = list(repo_root.glob("*.py")) + (list(pkg.rglob("*.py")) if pkg.is_dir() else [])
    newest = 0.0
    for p in files:
        try:
            newest = max(newest, p.stat().st_mtime)
        except OSError:
            continue
    return newest


def _git_head(repo_root: Path) -> str:
    """Return current git HEAD hash, or empty string if unavailable."""
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, check=False, timeout=5)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def _maybe_self_reload(
    config: dict[str, Any],
    repo_root: Path,
    start_sig: tuple[float, str],
    failed_sig: tuple[float, str] | None,
) -> tuple[float, str] | None:
    """Smoke-test updated code and re-exec daemon via os.execv if .py mtime or git HEAD changed."""
    cur_sig = (_newest_py_mtime(repo_root), _git_head(repo_root))
    if cur_sig == start_sig or cur_sig == failed_sig:
        return failed_sig
    venv_py = Path("~/venv-ai/bin/python").expanduser()
    smoke_py = str(venv_py) if venv_py.is_file() else sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    try:
        proc = subprocess.run([smoke_py, "-c", "import jarvis"], cwd=str(repo_root), env=env, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode == 0:
            os.chdir(repo_root)
            os.execv(sys.executable, [sys.executable, "-m", "jarvis.runner", *sys.argv[1:]])
        tb = (proc.stderr or proc.stdout or f"import jarvis exited {proc.returncode}").strip()
    except Exception:
        tb = traceback.format_exc()
    log_runner_step(config, task_id="daemon", step_num=0, status="error", action="self_reload_failed", detail=tb)
    print(f"Daemon self-reload smoke test failed; keeping old code:\n{tb}", file=sys.stderr, flush=True)
    return cur_sig


def run_loop(
    cfg: dict[str, Any] | None = None,
    *,
    poll_interval: float = 5.0,
    max_iterations: int | None = None,
    print_startup_report: bool = True,
) -> int:
    """Daemon loop: print startup report once, recover stuck work, then poll and run queued tasks until STOP."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    (get_path(config, "logs_dir") / "runner").mkdir(parents=True, exist_ok=True)
    jarvis_home = get_path(config, "jarvis_home")
    repo_root = jarvis_home if (jarvis_home / "jarvis").is_dir() else Path(__file__).resolve().parent.parent
    start_sig = (_newest_py_mtime(repo_root), _git_head(repo_root))
    failed_sig: tuple[float, str] | None = None

    try:
        from jarvis.resilience import check_wake_and_recover, recover_unfinished_work

        recover_unfinished_work(config, run_queued=False)
    except Exception:
        check_wake_and_recover = None  # type: ignore[assignment]

    if print_startup_report:
        try:
            from jarvis.report import format_report, generate_report

            print(format_report(generate_report(config)), flush=True)
        except Exception:
            pass

    iterations = 0
    while True:
        if is_stopped(config):
            log_runner_step(config, task_id="daemon", step_num=0, status="stopped", action="STOP", detail="Kill switch active")
            return 2
        if check_wake_and_recover is not None:
            try:
                check_wake_and_recover(config, gap_threshold_s=max(60.0, float(poll_interval) * 6))
            except Exception:
                pass
        failed_sig = _maybe_self_reload(config, repo_root, start_sig, failed_sig)
        try:
            res = _run_task_cycle(config)
        except KillSwitchActiveError:
            return 2
        if res is not None:
            failed_sig = _maybe_self_reload(config, repo_root, start_sig, failed_sig)
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            return 0
        if res is None:
            time.sleep(max(0.2, float(poll_interval)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis autonomous bounded task runner")
    parser.add_argument("--once", action="store_true", help="Claim and run one queued task, then exit")
    parser.add_argument("--poll-seconds", type=float, default=5.0, help="Idle poll interval in daemon loop")
    parser.add_argument("--no-startup-report", action="store_true", help="Skip printing morning report on startup")
    args = parser.parse_args(argv)

    cfg = load_config()
    try:
        if args.once:
            out = _run_task_cycle(cfg)
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        return run_loop(cfg, poll_interval=args.poll_seconds, print_startup_report=not args.no_startup_report)
    except KillSwitchActiveError as exc:
        print(f"HALTED: {exc}")
        return 2




def run_db_task_cycle(
    cfg: dict[str, Any] | None = None,
    *,
    db_path: Path | str | None = None,
    step_fn: Any = None,
    max_wall_clock_sec: float = 300.0,
) -> dict[str, Any] | None:
    """Pick up any in-flight (planning/acting) or queued task from data/tasks.db and step it."""
    from jarvis.core import build_default_registry, execute_step, plan_goal
    from jarvis.statemachine import TaskStateMachine, call_tool_with_retry, run_task_from_db

    config = cfg or load_config()
    assert_not_stopped(config, "db runner cycle")
    resolved_db = _resolve_tasks_db_path(config, db_path)
    sm = TaskStateMachine(resolved_db)
    task = sm.next_resumable_or_queued()
    if task is None:
        return None

    def _default_step(cur_task: dict[str, Any], next_step: int) -> dict[str, Any]:
        assert_not_stopped(config, f"db step {next_step}")
        if step_fn is not None:
            ok, out, err = call_tool_with_retry(
                sm,
                cur_task["id"],
                f"step_{next_step}",
                lambda: step_fn(cur_task, next_step),
            )
            if not ok:
                return {"failed": True, "reason": err or f"tool_failed step={next_step}"}
            return out or {"done": True, "reason": f"completed step={next_step}"}

        registry = build_default_registry()
        payload = cur_task.get("payload") if isinstance(cur_task.get("payload"), dict) else {}
        plan = payload.get("plan")
        payload_patch: dict[str, Any] = {}
        if not isinstance(plan, list):
            planned = plan_goal(str(cur_task.get("goal") or ""), registry, config)
            if isinstance(planned, list):
                plan = list(planned)
            elif isinstance(planned, dict):
                raw_steps = planned.get("steps")
                if not isinstance(raw_steps, list):
                    raw_steps = planned.get("plan")
                plan = list(raw_steps) if isinstance(raw_steps, list) else []
            else:
                plan = []
            payload_patch["plan"] = plan

        if not plan:
            return {
                "done": True,
                "reason": f"no_steps_planned step={next_step}",
                "payload_patch": payload_patch,
                "result_patch": {"status": "done", "steps_executed": 0},
            }

        idx = next_step - 1
        if idx >= len(plan):
            return {
                "done": True,
                "reason": f"completed_plan step={next_step} total={len(plan)}",
                "result_patch": {"status": "done", "steps_executed": len(plan)},
            }

        step_spec = plan[idx] if isinstance(plan[idx], dict) else {}
        tool_name = str(step_spec.get("tool") or f"step_{next_step}")
        assert_not_stopped(config, f"db step {next_step} {tool_name}")

        ok, out, err = call_tool_with_retry(
            sm,
            cur_task["id"],
            tool_name,
            lambda: execute_step(step_spec, registry, config),
        )
        if not ok:
            return {
                "failed": True,
                "reason": err or f"tool_failed step={next_step}",
                "payload_patch": payload_patch,
                "result_patch": {f"step_{next_step}": {"ok": False, "error": err}},
            }

        if isinstance(out, dict) and (out.get("waiting_approval") or out.get("status") == "pending_approval"):
            return {
                "waiting_approval": True,
                "reason": str(out.get("reason") or f"approval_required step={next_step} tool={tool_name}"),
                "payload_patch": payload_patch,
                "result_patch": {f"step_{next_step}": out},
            }

        if isinstance(out, dict) and out.get("ok") is False:
            out_err = out.get("error")
            if not out_err and isinstance(out.get("output"), dict):
                out_err = out["output"].get("error")
            return {
                "failed": True,
                "reason": str(out.get("reason") or out_err or out.get("status") or f"step_failed step={next_step}"),
                "payload_patch": payload_patch,
                "result_patch": {f"step_{next_step}": out},
            }

        is_last = (idx + 1) >= len(plan)
        return {
            "done": is_last,
            "reason": f"executed_step {next_step}/{len(plan)}",
            "payload_patch": payload_patch,
            "result_patch": {f"step_{next_step}": out},
        }

    return run_task_from_db(
        sm,
        task["id"],
        _default_step,
        max_wall_clock_sec=max_wall_clock_sec,
    )


if __name__ == "__main__":
    raise SystemExit(main())

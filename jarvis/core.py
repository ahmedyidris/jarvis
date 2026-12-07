"""Jarvis core autonomous loop: task queue, tool registry, planner, and executor.

Design rules reused from ~/jarvis-x (code/reply/planner.py, resolver.py, tools/base.py,
guard.js) and ~/reference/mystic-oasis-core (action_gate.rs):
- Every callable tool must be declared in ToolRegistry with an explicit risk_level:
  'read_only', 'safe_local', or 'risky'.
- Unknown tools are refused and logged.
- Any 'risky' action routes strictly through jarvis/approvals.py (never runs without
  manual user move from approvals/pending/ -> approvals/approved/).
- Kill switch (~/jarvis/STOP) halts planning and execution immediately.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable
import uuid

from jarvis.approvals import mark_approved_executed, require_or_queue
from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    assert_not_stopped,
    check_ram_headroom,
    is_stopped,
    read_recent_actions,
    redact_text,
    sanitize_record,
)

VALID_RISK_LEVELS = ("read_only", "safe_local", "risky")


@dataclass(frozen=True)
class ToolSpec:
    """Registered tool specification with explicit safety classification."""

    name: str
    risk_level: str
    description: str
    arg_keys: tuple[str, ...]
    handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    approval_action_type: str | None = None


class ToolRegistry:
    """Whitelist registry mapping tool names to risk-classified handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.risk_level not in VALID_RISK_LEVELS:
            raise ValueError(f"Invalid risk_level {spec.risk_level!r}; expected {VALID_RISK_LEVELS}")
        if spec.risk_level == "risky" and not spec.approval_action_type:
            raise ValueError(f"Risky tool {spec.name!r} must declare approval_action_type")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "risk_level": spec.risk_level,
                "description": spec.description,
                "arg_keys": list(spec.arg_keys),
                "approval_action_type": spec.approval_action_type,
            }
            for spec in sorted(self._tools.values(), key=lambda s: s.name)
        ]


def _tool_system_health(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        from jarvis.health import collect_health_status

        return collect_health_status(cfg)
    except ImportError:
        ram = check_ram_headroom(cfg, heavy_job=False)
        return {
            "stopped": is_stopped(cfg),
            "ram": ram["meminfo"],
            "ram_ok": ram["ok"],
        }


def _tool_list_approvals(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.approvals import list_requests

    pending = list_requests(get_path(cfg, "approvals_pending_dir"))
    approved = list_requests(get_path(cfg, "approvals_approved_dir"))
    return {
        "pending_count": len(pending),
        "approved_count": len(approved),
        "pending": [
            {"file": p.name, "action_type": d.get("action_type"), "description": d.get("description")}
            for p, d in pending
        ],
    }


def _tool_list_clips(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    inbox = get_path(cfg, "clips_inbox")
    drafts = get_path(cfg, "clips_drafts")
    inbox_files = sorted(p.name for p in inbox.iterdir() if p.is_file()) if inbox.is_dir() else []
    draft_files = sorted(p.name for p in drafts.iterdir() if p.is_file()) if drafts.is_dir() else []
    return {"inbox": inbox_files, "drafts": draft_files}


def _tool_paper_summary(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.paper_trader import get_digest_summary

    return {"summary": get_digest_summary(cfg)}


def _tool_recall_memory(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query", "")).strip()
    try:
        from jarvis.memory import MemoryStore

        store = MemoryStore(cfg)
        hits = store.recall(query, limit=int(args.get("limit", 5)))
        return {"query": query, "hits": hits}
    except ImportError:
        return {"query": query, "hits": [], "note": "Memory module not initialized yet."}


def _tool_save_note(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    title = str(args.get("title", "Jarvis Learning Note")).strip() or "Jarvis Learning Note"
    content = str(args.get("content", "")).strip()
    if not content:
        return {"error": "content is required"}
    tags = args.get("tags") or ["learning"]
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]

    try:
        from jarvis.memory import MemoryStore

        store = MemoryStore(cfg)
        res = store.remember(
            title=title,
            content=content,
            tags=list(tags),
            source="jarvis.core",
        )
        return res
    except ImportError:
        # Clean safe fallback before Phase B memory module is added
        notes_file = get_path(cfg, "data_dir") / "notes.jsonl"
        notes_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "title": title,
            "content": content,
            "tags": list(tags),
        }
        with notes_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitize_record(entry)) + "\n")
        return {"saved_to": str(notes_file), "title": title}


def _tool_draft_income_asset(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Write a safe local draft (script, pitch, or research checklist) under data/drafts."""
    slug_raw = str(args.get("title", "income-draft")).strip().lower()
    slug = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in slug_raw).strip("-") or "draft"
    body = str(args.get("body", "")).strip()
    if not body:
        return {"error": "body is required"}
    drafts_dir = get_path(cfg, "data_dir") / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = drafts_dir / f"{stamp}_{slug[:48]}.md"
    out_path.write_text(body + "\n", encoding="utf-8")
    return {"draft_path": str(out_path), "bytes": out_path.stat().st_size}


def _tool_generate_digest(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.digest import generate_daily_digest

    out = generate_daily_digest(cfg)
    return {"digest_path": str(out)}


def _tool_get_weather(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.skill_weather import tool_get_weather

    return tool_get_weather(args, cfg)


def _tool_check_url_watchers(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.skill_url_watcher import tool_check_url_watchers

    return tool_check_url_watchers(args, cfg)


def _tool_scan_file_intel(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    from jarvis.skill_file_intel import tool_scan_file_intel

    return tool_scan_file_intel(args, cfg)


def _tool_queue_public_post(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    # Called only AFTER approvals.py confirms manual approval exists in approvals/approved/.
    return {
        "executed": True,
        "approved": True,
        "status": "approved_ready_for_manual_or_authorized_post",
        "platform": str(args.get("platform", "unspecified")),
        "summary": str(args.get("description", args.get("caption", "Approved public action")))[:200],
    }


def _tool_queue_outreach_message(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "executed": True,
        "approved": True,
        "status": "approved_ready_for_send",
        "recipient": str(args.get("recipient", "unspecified")),
        "subject": str(args.get("subject", ""))[:160],
    }


def _tool_queue_spend(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "executed": True,
        "approved": True,
        "status": "approved_spend_authorized",
        "item": str(args.get("description", "unspecified"))[:160],
    }


def build_default_registry() -> ToolRegistry:
    """Create the default whitelisted tool registry with explicit risk levels."""
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="get_system_health",
            risk_level="read_only",
            description="Check RAM, disk space, running services, pending approvals, and kill switch.",
            arg_keys=(),
            handler=_tool_system_health,
        )
    )
    reg.register(
        ToolSpec(
            name="list_approvals",
            risk_level="read_only",
            description="List pending and approved human-gate requests.",
            arg_keys=(),
            handler=_tool_list_approvals,
        )
    )
    reg.register(
        ToolSpec(
            name="list_clips",
            risk_level="read_only",
            description="List MP4 files waiting in inbox and vertical highlights in drafts.",
            arg_keys=(),
            handler=_tool_list_clips,
        )
    )
    reg.register(
        ToolSpec(
            name="get_paper_summary",
            risk_level="read_only",
            description="Read the paper-only trading portfolio summary (fake money only).",
            arg_keys=(),
            handler=_tool_paper_summary,
        )
    )
    reg.register(
        ToolSpec(
            name="recall_memory",
            risk_level="read_only",
            description="Search Jarvis Second Brain markdown wiki and SQLite FTS5 memory.",
            arg_keys=("query", "limit"),
            handler=_tool_recall_memory,
        )
    )
    reg.register(
        ToolSpec(
            name="save_note",
            risk_level="safe_local",
            description="Save a structured learning note into Jarvis memory.",
            arg_keys=("title", "content", "tags"),
            handler=_tool_save_note,
        )
    )
    reg.register(
        ToolSpec(
            name="draft_income_asset",
            risk_level="safe_local",
            description="Create a local markdown draft (outreach, video script, gig proposal) inside data/drafts/.",
            arg_keys=("title", "body"),
            handler=_tool_draft_income_asset,
        )
    )
    reg.register(
        ToolSpec(
            name="generate_digest",
            risk_level="safe_local",
            description="Generate today's daily digest report under logs/digest-YYYYMMDD.txt.",
            arg_keys=(),
            handler=_tool_generate_digest,
        )
    )
    reg.register(
        ToolSpec(
            name="get_weather",
            risk_level="read_only",
            description="Fetch current weather for a city using the free keyless Open-Meteo API.",
            arg_keys=("city",),
            handler=_tool_get_weather,
        )
    )
    reg.register(
        ToolSpec(
            name="check_url_watchers",
            risk_level="safe_local",
            description="Check enabled public URL watchers in config/watchers.json and report changes.",
            arg_keys=(),
            handler=_tool_check_url_watchers,
        )
    )
    reg.register(
        ToolSpec(
            name="scan_file_intel",
            risk_level="read_only",
            description="Scan package caches and stale backup/temp files read-only.",
            arg_keys=(),
            handler=_tool_scan_file_intel,
        )
    )
    reg.register(
        ToolSpec(
            name="post_public",
            risk_level="risky",
            description="Publish content publicly (YouTube/TikTok/X/Whop). Always gated behind approvals/pending/.",
            arg_keys=("platform", "title", "caption", "clip_path", "description"),
            handler=_tool_queue_public_post,
            approval_action_type="post_public",
        )
    )
    reg.register(
        ToolSpec(
            name="send_outreach",
            risk_level="risky",
            description="Send an email or client message externally. Always gated behind approvals/pending/.",
            arg_keys=("recipient", "subject", "body", "channel", "description"),
            handler=_tool_queue_outreach_message,
            approval_action_type="send_message",
        )
    )
    reg.register(
        ToolSpec(
            name="spend_money",
            risk_level="risky",
            description="Any financial spend, purchase, or paid API action. Always gated behind approvals/pending/.",
            arg_keys=("amount_usd", "vendor", "description"),
            handler=_tool_queue_spend,
            approval_action_type="spend_money",
        )
    )
    return reg


class TaskQueue:
    """Atomic JSON task queue stored at data/tasks.json."""

    def __init__(self, cfg: dict[str, Any] | None = None, queue_path: Path | None = None):
        self.cfg = cfg or load_config()
        ensure_runtime_dirs(self.cfg)
        self.path = queue_path or (get_path(self.cfg, "data_dir") / "tasks.json")

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self, tasks: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        max_items = int(self.cfg.get("core", {}).get("max_task_queue_size", 200))
        if len(tasks) > max_items:
            tasks = tasks[-max_items:]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def enqueue(self, goal: str, *, priority: int = 5, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        tasks = self._load()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        task = {
            "id": f"task_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            "goal": str(goal).strip(),
            "priority": int(priority),
            "status": "pending",
            "metadata": sanitize_record(metadata or {}),
            "created_at": now,
            "updated_at": now,
            "plan": None,
            "results": [],
        }
        tasks.append(task)
        self._save(tasks)
        append_action(
            action="task_enqueue",
            risk_level="safe_local",
            status="queued",
            detail={"task_id": task["id"], "goal": task["goal"]},
            cfg=self.cfg,
        )
        return task

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        tasks = self._load()
        if status is not None:
            tasks = [t for t in tasks if t.get("status") == status]
        return sorted(tasks, key=lambda t: (int(t.get("priority", 5)), str(t.get("created_at", ""))))

    def next_pending(self) -> dict[str, Any] | None:
        pending = self.list_tasks(status="pending")
        return pending[0] if pending else None

    def update_task(self, task_id: str, **updates: Any) -> dict[str, Any] | None:
        tasks = self._load()
        updated_item = None
        for item in tasks:
            if item.get("id") == task_id:
                item.update(updates)
                item["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                updated_item = item
                break
        if updated_item is not None:
            self._save(tasks)
        return updated_item


def _offline_fallback_plan(goal: str, registry: ToolRegistry) -> dict[str, Any]:
    """Deterministic local planner when Groq is offline or returns invalid JSON."""
    q = goal.lower()
    steps: list[dict[str, Any]] = []

    if any(w in q for w in ("health", "ram", "memory stats", "disk", "status", "system")):
        steps.append({"tool": "get_system_health", "args": {}, "why": "Inspect current RAM, disk, and service status."})
    if any(w in q for w in ("clip", "video", "inbox", "draft", "youtube", "tiktok", "whop")):
        steps.append({"tool": "list_clips", "args": {}, "why": "Check existing MP4 inbox and highlight drafts."})
    if any(w in q for w in ("paper", "trade", "stock", "portfolio")):
        steps.append({"tool": "get_paper_summary", "args": {}, "why": "Read simulated paper portfolio summary."})
    if any(w in q for w in ("approval", "pending")):
        steps.append({"tool": "list_approvals", "args": {}, "why": "Review pending human approval requests."})
    if any(w in q for w in ("weather", "forecast", "temperature")):
        steps.append({"tool": "get_weather", "args": {}, "why": "Check current weather via free Open-Meteo API."})
    if any(w in q for w in ("url watch", "watch url", "watcher", "release check")):
        steps.append({"tool": "check_url_watchers", "args": {}, "why": "Check configured public URL watchers."})
    if any(w in q for w in ("file intel", "backup clutter", "stale backup", "cache size")):
        steps.append({"tool": "scan_file_intel", "args": {}, "why": "Scan caches and stale backup files read-only."})
    if any(w in q for w in ("earn", "money", "income", "lead", "pitch", "proposal", "gig", "script")):
        steps.append(
            {
                "tool": "draft_income_asset",
                "args": {
                    "title": f"plan-{goal[:28]}",
                    "body": f"# Goal Draft\n\nGoal: {goal}\n\nNext safe prep steps drafted offline for manual review.\n",
                },
                "why": "Prepare safe local draft in data/drafts/ without touching external services.",
            }
        )
    if any(w in q for w in ("post", "publish", "upload")):
        steps.append(
            {
                "tool": "post_public",
                "args": {"platform": "youtube_shorts", "description": f"Draft post request for goal: {goal[:120]}"},
                "why": "Queue outward-facing publish request for human approval.",
            }
        )
    if any(w in q for w in ("send", "email", "message", "outreach")):
        steps.append(
            {
                "tool": "send_outreach",
                "args": {"recipient": "pending_selection", "description": f"Outreach for goal: {goal[:120]}"},
                "why": "Queue external message for human approval.",
            }
        )

    if not steps:
        steps.append({"tool": "recall_memory", "args": {"query": goal[:80]}, "why": "Recall prior notes relevant to goal."})
        steps.append({"tool": "get_system_health", "args": {}, "why": "Verify local readiness before acting."})

    # Validate every step exists in registry and cap length.
    valid_steps = [s for s in steps if registry.get(s["tool"]) is not None][:5]
    return {
        "source": "offline_fallback",
        "model": None,
        "summary": f"Offline rule plan for: {goal[:100]}",
        "steps": valid_steps,
    }


def plan_goal(
    goal: str,
    registry: ToolRegistry,
    cfg: dict[str, Any] | None = None,
    *,
    brain: GroqBrain | None = None,
    memory_context: str = "",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Break a goal into concrete steps using brain.py (Groq) with offline fallback."""
    config = cfg or load_config()
    assert_not_stopped(config, "planning")
    log = logger or setup_logger("jarvis.core", get_path(config, "logs_dir") / "core.log")
    max_steps = max(1, min(8, int(config.get("core", {}).get("max_plan_steps", 5))))

    # Auto-recall Phase B memory context if caller did not supply it yet.
    recalled_block = memory_context.strip()
    if not recalled_block:
        try:
            from jarvis.memory import MemoryStore

            recalled_block = MemoryStore(config).recall_as_context(goal)
        except Exception:
            recalled_block = ""

    tools_desc = "\n".join(
        f"- {t['name']} (risk={t['risk_level']}, args={t['arg_keys']}): {t['description']}"
        for t in registry.list_specs()
    )
    system_prompt = (
        "You are Jarvis, an autonomous personal assistant running on a Chromebook. "
        "Your main purpose is helping the user earn money safely while strictly obeying limits. "
        "Break the user's goal into an ordered plan using ONLY tools from the registry below. "
        f"Return strict JSON: {{\"summary\": \"short goal summary\", \"steps\": [{{\"tool\": \"<name>\", \"args\": {{...}}, \"why\": \"short reason\"}}]}} "
        f"with at most {max_steps} steps. Do not include secrets.\n\n"
        f"Registered tools:\n{tools_desc}"
    )
    user_parts = [f"Goal: {redact_text(goal)}"]
    if recalled_block:
        user_parts.append(f"Relevant Second Brain memory:\n{redact_text(recalled_block[:3000])}")
    user_prompt = "\n\n".join(user_parts)

    client = brain or GroqBrain(config, logger=log)
    res = client.ask_json(system_prompt, user_prompt)
    if not res.ok or not isinstance(res.parsed_json, dict):
        plan = _offline_fallback_plan(goal, registry)
        append_action(
            action="plan_goal",
            risk_level="read_only",
            status="offline_fallback",
            detail={"goal": goal, "step_count": len(plan["steps"]), "error": res.error},
            cfg=config,
        )
        return plan

    raw_steps = res.parsed_json.get("steps")
    cleaned_steps: list[dict[str, Any]] = []
    if isinstance(raw_steps, list):
        for item in raw_steps[:max_steps]:
            if not isinstance(item, dict):
                continue
            tool_name = str(item.get("tool", "")).strip()
            if not tool_name:
                continue
            raw_args = item.get("args")
            args_dict = raw_args if isinstance(raw_args, dict) else {}
            spec = registry.get(tool_name)
            if spec is not None:
                args_dict = {k: v for k, v in args_dict.items() if k in spec.arg_keys}
            cleaned_steps.append(
                {
                    "tool": tool_name,
                    "args": args_dict,
                    "why": str(item.get("why", ""))[:200],
                }
            )

    if not cleaned_steps:
        plan = _offline_fallback_plan(goal, registry)
        append_action(
            action="plan_goal",
            risk_level="read_only",
            status="offline_fallback_empty_steps",
            detail={"goal": goal},
            cfg=config,
        )
        return plan

    plan = {
        "source": "groq",
        "model": res.model,
        "summary": str(res.parsed_json.get("summary", goal))[:240],
        "steps": cleaned_steps,
    }
    append_action(
        action="plan_goal",
        risk_level="read_only",
        status="ok",
        detail={"goal": goal, "model": res.model, "step_count": len(cleaned_steps)},
        cfg=config,
    )
    return plan


def execute_step(
    step: dict[str, Any],
    registry: ToolRegistry,
    cfg: dict[str, Any],
    *,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute one whitelisted step, gating any risky tool via approvals.py."""
    assert_not_stopped(cfg, f"step {step.get('tool')}")
    log = logger or setup_logger("jarvis.core", get_path(cfg, "logs_dir") / "core.log")
    tool_name = str(step.get("tool", "")).strip()
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    spec = registry.get(tool_name)
    t0 = time.monotonic()

    if spec is None:
        duration_ms = (time.monotonic() - t0) * 1000
        append_action(
            action=tool_name or "<empty>",
            risk_level="unknown",
            status="rejected_unknown_tool",
            detail={"why": step.get("why", "")},
            duration_ms=duration_ms,
            cfg=cfg,
        )
        log.warning("Refused unwhitelisted tool '%s'", tool_name)
        return {"tool": tool_name, "status": "rejected_unknown_tool", "ok": False}

    filtered_args = {k: v for k, v in args.items() if k in spec.arg_keys}

    if spec.risk_level == "risky":
        action_type = spec.approval_action_type or "post_public"
        payload = {"tool": spec.name, **filtered_args}
        match_key = "clip_path" if "clip_path" in payload else "tool"
        desc = str(filtered_args.get("description") or f"Execute risky tool '{spec.name}'")
        decision = require_or_queue(
            action_type=action_type,
            source="jarvis.core",
            description=desc,
            payload=payload,
            match_key=match_key,
            cfg=cfg,
        )
        duration_ms = (time.monotonic() - t0) * 1000
        if not decision.approved:
            append_action(
                action=spec.name,
                risk_level=spec.risk_level,
                status="pending_approval",
                detail={"pending_file": str(decision.pending_file), "action_type": action_type},
                duration_ms=duration_ms,
                cfg=cfg,
            )
            return {
                "tool": spec.name,
                "risk_level": spec.risk_level,
                "status": "pending_approval",
                "ok": False,
                "pending_file": str(decision.pending_file),
            }

        try:
            output = spec.handler(filtered_args, cfg)
            mark_approved_executed(decision.approved_file, note=f"Executed via jarvis.core ({spec.name})")
            status = "executed_approved"
            ok = "error" not in output
        except Exception as exc:
            output = {"error": str(exc)}
            status = "error"
            ok = False

        append_action(
            action=spec.name,
            risk_level=spec.risk_level,
            status=status,
            detail=output,
            duration_ms=(time.monotonic() - t0) * 1000,
            cfg=cfg,
        )
        return {"tool": spec.name, "risk_level": spec.risk_level, "status": status, "ok": ok, "output": output}

    # Read-only or safe_local whitelisted tool execution
    try:
        output = spec.handler(filtered_args, cfg)
        status = "error" if (isinstance(output, dict) and "error" in output) else "ok"
        ok = status == "ok"
    except Exception as exc:
        output = {"error": f"{type(exc).__name__}: {exc}"}
        status = "error"
        ok = False

    duration_ms = (time.monotonic() - t0) * 1000
    append_action(
        action=spec.name,
        risk_level=spec.risk_level,
        status=status,
        detail=output,
        duration_ms=duration_ms,
        cfg=cfg,
    )
    return {"tool": spec.name, "risk_level": spec.risk_level, "status": status, "ok": ok, "output": output}


class JarvisCore:
    """High-level coordinator uniting Queue -> Memory Recall -> Plan -> Execute -> Learn."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        registry: ToolRegistry | None = None,
        brain: GroqBrain | None = None,
    ):
        self.cfg = cfg or load_config()
        ensure_runtime_dirs(self.cfg)
        self.logger = setup_logger("jarvis.core", get_path(self.cfg, "logs_dir") / "core.log")
        self.registry = registry or build_default_registry()
        self.queue = TaskQueue(self.cfg)
        self.brain = brain or GroqBrain(self.cfg, logger=self.logger)

    def run_goal(self, goal: str, *, enqueue: bool = True) -> dict[str, Any]:
        assert_not_stopped(self.cfg, "run_goal")
        task = self.queue.enqueue(goal) if enqueue else None
        plan = plan_goal(goal, self.registry, self.cfg, brain=self.brain, logger=self.logger)
        if task is not None:
            self.queue.update_task(task["id"], status="planned", plan=plan)

        results: list[dict[str, Any]] = []
        blocked_approval = False
        halted = False
        for step in plan.get("steps", []):
            try:
                step_res = execute_step(step, self.registry, self.cfg, logger=self.logger)
            except KillSwitchActiveError as exc:
                halted = True
                results.append({"tool": step.get("tool"), "status": "halted_by_stop_file", "ok": False, "error": str(exc)})
                break
            results.append(step_res)
            if step_res.get("status") == "pending_approval":
                blocked_approval = True

        final_status = "halted" if halted else ("blocked_approval" if blocked_approval else "done")
        if task is not None:
            self.queue.update_task(task["id"], status=final_status, results=results)

        # Learn outcome into Phase B Second Brain memory when available (never fatal).
        try:
            from jarvis.memory import MemoryStore

            MemoryStore(self.cfg).record_task_outcome(goal=goal, plan=plan, results=results, status=final_status)
        except Exception:
            pass

        return {
            "task_id": task["id"] if task else None,
            "goal": goal,
            "status": final_status,
            "plan": plan,
            "results": results,
        }

    def run_next_task(self) -> dict[str, Any] | None:
        assert_not_stopped(self.cfg, "run_next_task")
        task = self.queue.next_pending()
        if task is None:
            return None
        plan = plan_goal(task["goal"], self.registry, self.cfg, brain=self.brain, logger=self.logger)
        self.queue.update_task(task["id"], status="planned", plan=plan)
        results: list[dict[str, Any]] = []
        blocked = False
        halted = False
        for step in plan.get("steps", []):
            try:
                res = execute_step(step, self.registry, self.cfg, logger=self.logger)
            except KillSwitchActiveError as exc:
                halted = True
                results.append({"tool": step.get("tool"), "status": "halted_by_stop_file", "ok": False, "error": str(exc)})
                break
            results.append(res)
            if res.get("status") == "pending_approval":
                blocked = True
        final_status = "halted" if halted else ("blocked_approval" if blocked else "done")
        self.queue.update_task(task["id"], status=final_status, results=results)
        return {"task_id": task["id"], "goal": task["goal"], "status": final_status, "plan": plan, "results": results}


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv and effective_argv[0] == "status":
        from jarvis.health import main as health_main

        return health_main(effective_argv[1:])

    parser = argparse.ArgumentParser(description="Jarvis Core task queue, planner, and safe executor")
    parser.add_argument("--status", action="store_true", help="Show Jarvis health and safety status")
    parser.add_argument("--enqueue", type=str, help="Enqueue a goal onto the task queue without running yet")
    parser.add_argument("--priority", type=int, default=5, help="Task priority (1=highest)")
    parser.add_argument("--run-next", action="store_true", help="Plan and execute the next pending task")
    parser.add_argument("--goal", type=str, help="Enqueue, plan, and execute a goal immediately")
    parser.add_argument("--list-tasks", action="store_true", help="Show queued and completed tasks")
    parser.add_argument("--list-tools", action="store_true", help="Show whitelisted tools and risk levels")
    parser.add_argument("--actions", type=int, default=0, help="Print the last N logged actions")
    args = parser.parse_args(effective_argv)

    cfg = load_config()
    core = JarvisCore(cfg)

    if args.status:
        from jarvis.health import main as health_main

        return health_main([])
    if args.list_tools:
        print(json.dumps(core.registry.list_specs(), indent=2))
        return 0
    if args.list_tasks:
        print(json.dumps(core.queue.list_tasks(), indent=2))
        return 0
    if args.actions > 0:
        print(json.dumps(read_recent_actions(cfg, limit=args.actions), indent=2))
        return 0
    if args.enqueue:
        task = core.queue.enqueue(args.enqueue, priority=args.priority)
        print(json.dumps(task, indent=2))
        return 0

    try:
        if args.run_next:
            out = core.run_next_task()
            print(json.dumps(out or {"status": "queue_empty"}, indent=2))
            return 0
        if args.goal:
            out = core.run_goal(args.goal)
            print(json.dumps(out, indent=2))
            return 0
    except KillSwitchActiveError as exc:
        print(json.dumps({"status": "halted", "error": str(exc)}, indent=2))
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

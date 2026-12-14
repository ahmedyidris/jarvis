"""Daily autonomous income loop for Jarvis.

Reviews goals in data/goals.json, recalls Phase B Second Brain memory and local
artifacts (draft clips, paper portfolio, health), proposes the 3 best income
actions for the day (using GroqBrain when online, grounded offline fallback when
offline), completes safe local prep work (notes, scripts, outreach templates,
clip submission briefs) under data/drafts/, and routes every outward-facing action
strictly through jarvis/approvals.py (approvals/pending/).

Halts immediately whenever the kill switch file (~/jarvis/STOP) exists.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from jarvis.approvals import require_or_queue
from jarvis.companion_state import is_offline_first
from jarvis.brain import GroqBrain
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.memory import MemoryStore
from jarvis.safety import (
    KillSwitchActiveError,
    append_action,
    assert_not_stopped,
    check_ram_headroom,
    redact_text,
    sanitize_record,
)

DEFAULT_GOALS = [
    {
        "id": "goal_bilingual_ai",
        "title": "Bilingual AI Training & Arabic Micro-Gigs (Day-1 Cash Flow)",
        "channel": "Outlier AI / Mindrift / Khamsat / Mostaql",
        "priority": 1,
        "status": "active",
        "target_note": "$7.50-$15/hr async tasks + Cenoa/Elevate Pay/Grey USD ACH payout rail.",
    },
    {
        "id": "goal_short_form_clips",
        "title": "Short-Form Vertical Highlights -> Whop Content Rewards & Shorts",
        "channel": "Whop Content Rewards / YouTube Shorts / TikTok",
        "priority": 2,
        "status": "active",
        "target_note": "Turn inbox MP4s into 720x1280 highlight clips and queue approved publish packs.",
    },
    {
        "id": "goal_b2b_retainers",
        "title": "Outbound B2B Lead-Gen & Automation Retainers",
        "channel": "Direct Outreach / Upwork / Mostaql",
        "priority": 3,
        "status": "active",
        "target_note": "Draft clean outreach sequences and workflow scopes ($400-$750/mo); queue sends for approval.",
    },
    {
        "id": "goal_oasis_engineer",
        "title": "Oasis Engineer PC Diagnostic Service ($39/$59/$89)",
        "channel": "Direct Diagnostic + Fix Upsell",
        "priority": 4,
        "status": "active",
        "target_note": "Prepare free diagnostic offer notes and 3 discovery call scripts.",
    },
]


def _goals_path(cfg: dict[str, Any]) -> Path:
    return get_path(cfg, "data_dir") / "goals.json"


def _state_path(cfg: dict[str, Any]) -> Path:
    return get_path(cfg, "data_dir") / "autonomy_state.json"


def load_goals(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load goals from data/goals.json, seeding defaults on first run."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    gpath = _goals_path(config)
    if not gpath.is_file():
        save_goals(DEFAULT_GOALS, config)
        return list(DEFAULT_GOALS)
    try:
        data = json.loads(gpath.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    except (OSError, json.JSONDecodeError):
        pass
    save_goals(DEFAULT_GOALS, config)
    return list(DEFAULT_GOALS)


def save_goals(goals: list[dict[str, Any]], cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    gpath = _goals_path(config)
    tmp = gpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(sanitize_record(goals), indent=2), encoding="utf-8")
    os.replace(tmp, gpath)
    return gpath


def add_goal(
    title: str,
    *,
    channel: str = "General Income",
    priority: int = 2,
    target_note: str = "",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = cfg or load_config()
    goals = load_goals(config)
    slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:32] or "custom"
    goal = {
        "id": f"goal_{slug}_{len(goals) + 1}",
        "title": redact_text(title).strip(),
        "channel": redact_text(channel).strip(),
        "priority": int(priority),
        "status": "active",
        "target_note": redact_text(target_note).strip(),
    }
    goals.append(goal)
    save_goals(goals, config)
    append_action(action="goal_added", risk_level="safe_local", status="ok", detail=goal, cfg=config)
    return goal


def _load_autonomy_state(cfg: dict[str, Any]) -> dict[str, Any]:
    path = _state_path(cfg)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_autonomy_state(state: dict[str, Any], cfg: dict[str, Any]) -> None:
    path = _state_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _list_highlight_drafts(cfg: dict[str, Any]) -> list[str]:
    drafts_dir = get_path(cfg, "clips_drafts")
    if not drafts_dir.is_dir():
        return []
    return sorted(p.name for p in drafts_dir.iterdir() if p.is_file() and "-highlight" in p.name)


def _offline_top3_proposals(
    goals: list[dict[str, Any]],
    highlight_clips: list[str],
    date_iso: str,
) -> list[dict[str, Any]]:
    clip_name = highlight_clips[0] if highlight_clips else "pending-inbox-highlight.mp4"
    active_goals = [g for g in goals if g.get("status", "active") == "active"]
    active_goals.sort(key=lambda g: int(g.get("priority", 5)))
    g1_title = active_goals[0]["title"] if active_goals else "Bilingual AI Training & Micro-Gigs"

    proposals = [
        {
            "id": f"{date_iso}_income_1_outlier_prep",
            "title": f"Complete 1 async bilingual AI/micro-gig block ({g1_title})",
            "goal_id": active_goals[0]["id"] if active_goals else "goal_bilingual_ai",
            "revenue_channel": "Outlier AI / Mindrift / Khamsat",
            "why": "Shortest path to verified USD earnings with zero software dependencies.",
            "safe_prep_title": "daily-ai-training-checklist",
            "safe_prep_body": (
                f"# Daily Income Action 1 — Bilingual AI & Micro-Gigs ({date_iso})\n\n"
                "- Block: 45–60 min asynchronous evaluation / micro-gig drafting.\n"
                "- Verify USD payout rail checklist (Cenoa / Elevate Pay / Grey).\n"
                "- Track completed tasks and invoices cleanly under ~/jarvis/data/memory/.\n"
            ),
            "outward_action": {
                "action_type": "use_login",
                "description": "Review & sign into Outlier / Mindrift / Khamsat portal to submit today's work (manual login only).",
                "payload": {"platforms": ["Outlier AI", "Mindrift", "Khamsat"], "date": date_iso},
            },
        },
        {
            "id": f"{date_iso}_income_2_clip_bounty",
            "title": f"Package highlight clip '{clip_name}' for Whop Content Rewards / Shorts",
            "goal_id": "goal_short_form_clips",
            "revenue_channel": "Whop Content Rewards / YouTube Shorts",
            "why": "Reuses already-rendered vertical highlights ($0.75-$2.50 CPM; 0 followers needed on Whop).",
            "safe_prep_title": "daily-clip-publishing-pack",
            "safe_prep_body": (
                f"# Daily Income Action 2 — Clip Distribution Prep ({date_iso})\n\n"
                f"- Target vertical clip: `{clip_name}`\n"
                "- Hook title options:\n"
                "  1. This 25-second moment explains the real leverage point\n"
                "  2. Watch this vertical cut before scrolling\n"
                "- Suggested tags: #shorts #highlights #creator #whop\n"
                "- Posting remains halted in approvals/pending/ until manually approved.\n"
            ),
            "outward_action": {
                "action_type": "post_public",
                "description": f"Submit vertical clip '{clip_name}' to Whop Content Rewards / YouTube Shorts",
                "payload": {"clip_name": clip_name, "platform": "whop_and_shorts", "date": date_iso},
            },
        },
        {
            "id": f"{date_iso}_income_3_b2b_outreach",
            "title": "Draft 5 short B2B lead-gen / automation retainer pitches",
            "goal_id": "goal_b2b_retainers",
            "revenue_channel": "Outbound B2B Retainers ($400-$750/mo)",
            "why": "Asynchronous cold outreach drafted locally compounds recurring monthly retainers.",
            "safe_prep_title": "daily-b2b-outreach-drafts",
            "safe_prep_body": (
                f"# Daily Income Action 3 — Outbound B2B Pitch Draft ({date_iso})\n\n"
                "Subject: Quick question on your weekly lead pipeline\n\n"
                "Draft body (edit target company & send only after moving approval JSON):\n"
                "Hi [Name], noticed [Observation]. I build lightweight, private automation and verified\n"
                "prospecting pipelines on a fixed weekly turn. Open to a 10-minute async sample audit?\n"
            ),
            "outward_action": {
                "action_type": "send_message",
                "description": f"Send approved batch of B2B outreach drafts prepared on {date_iso}",
                "payload": {"channel": "email", "batch_size": 5, "date": date_iso},
            },
        },
    ]
    return proposals


def _normalize_proposals(raw_items: Any, goals: list[dict[str, Any]], clips: list[str], date_iso: str, max_count: int) -> list[dict[str, Any]]:
    fallback = _offline_top3_proposals(goals, clips, date_iso)
    if not isinstance(raw_items, list) or not raw_items:
        return fallback[:max_count]

    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items[:max_count], start=1):
        if not isinstance(item, dict):
            continue
        title = redact_text(str(item.get("title", "")).strip())
        prep_body = redact_text(str(item.get("safe_prep_body", "")).strip())
        if not title:
            continue
        if not prep_body:
            prep_body = f"# {title}\n\nPrepared locally on {date_iso} for manual review.\n"
        outward = item.get("outward_action")
        clean_outward = None
        if isinstance(outward, dict) and outward.get("action_type") in {"post_public", "send_message", "spend_money", "use_login"}:
            clean_outward = {
                "action_type": str(outward["action_type"]),
                "description": redact_text(str(outward.get("description", title))[:220]),
                "payload": sanitize_record(outward.get("payload") if isinstance(outward.get("payload"), dict) else {}),
            }
        cleaned.append(
            {
                "id": f"{date_iso}_income_{idx}",
                "title": title[:160],
                "goal_id": str(item.get("goal_id", goals[0]["id"] if goals else "general")),
                "revenue_channel": redact_text(str(item.get("revenue_channel", "Income"))[:80]),
                "why": redact_text(str(item.get("why", ""))[:220]),
                "safe_prep_title": redact_text(str(item.get("safe_prep_title", f"daily-action-{idx}"))[:60]),
                "safe_prep_body": prep_body,
                "outward_action": clean_outward,
            }
        )
    return cleaned or fallback[:max_count]


def run_daily_autonomy(
    cfg: dict[str, Any] | None = None,
    *,
    brain: GroqBrain | None = None,
    target_date: datetime | None = None,
) -> dict[str, Any]:
    """Execute one daily goal review -> propose top 3 income actions -> safe prep -> queue outward approvals."""
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    logger = setup_logger("jarvis.autonomy", get_path(config, "logs_dir") / "autonomy.log")

    assert_not_stopped(config, "daily autonomy loop")
    ram = check_ram_headroom(config, heavy_job=False)
    now = target_date or datetime.now(timezone.utc)
    date_iso = now.strftime("%Y-%m-%d")
    date_compact = now.strftime("%Y%m%d")

    goals = load_goals(config)
    clips = _list_highlight_drafts(config)
    memory = MemoryStore(config)
    memory_context = memory.recall_as_context("income outlier whop clips b2b leads", limit=4)

    max_proposals = int(config.get("autonomy", {}).get("daily_max_proposals", 3))
    client = brain or GroqBrain(config, logger=logger)

    system_prompt = (
        "You are Jarvis, an autonomous Chromebook assistant focused on helping your owner earn real USD income safely. "
        "Review active goals and memory context, then propose the 3 highest-leverage income actions for today. "
        "Each proposal includes safe local preparation Jarvis can draft on disk AND an optional outward_action "
        "(post_public, send_message, spend_money, or use_login) which will ALWAYS wait in the manual approval queue. "
        'Reply strictly with JSON: {"proposals": [{"title": "...", "goal_id": "...", "revenue_channel": "...", '
        '"why": "...", "safe_prep_title": "slug", "safe_prep_body": "markdown draft", '
        '"outward_action": {"action_type": "post_public|send_message|spend_money|use_login", "description": "...", "payload": {}}}]}'
    )
    user_prompt = (
        f"Date: {date_iso}\n"
        f"Available RAM: {ram['available_mb']} MB (ok={ram['ok']})\n"
        f"Rendered highlight clips ready: {clips}\n"
        f"Active goals:\n{json.dumps(goals, indent=2)}\n\n"
        f"Relevant Second Brain memory:\n{memory_context}"
    )

    if brain is None and is_offline_first():
        proposals = _offline_top3_proposals(goals, clips, date_iso)[:max_proposals]
        source = "offline_first_companion"
    else:
        brain_res = client.ask_json(system_prompt, user_prompt, max_tokens=900)
        if brain_res.ok and isinstance(brain_res.parsed_json, dict):
            proposals = _normalize_proposals(brain_res.parsed_json.get("proposals"), goals, clips, date_iso, max_proposals)
            source = f"groq:{brain_res.model}"
        else:
            proposals = _offline_top3_proposals(goals, clips, date_iso)[:max_proposals]
            source = "offline_fallback"

    drafts_dir = get_path(config, "data_dir") / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    state = _load_autonomy_state(config)
    queued_ids = set(state.get("queued_proposal_ids", []))

    completed_items: list[dict[str, Any]] = []
    newly_queued_approvals = 0
    for prop in proposals:
        assert_not_stopped(config, f"proposal {prop['id']}")
        slug = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in prop["safe_prep_title"].lower()).strip("-") or "prep"
        prep_path = drafts_dir / f"{date_compact}_{slug[:48]}.md"
        prep_path.write_text(prop["safe_prep_body"].rstrip() + "\n", encoding="utf-8")

        approval_info: dict[str, Any] = {"status": "none_required"}
        outward = prop.get("outward_action")
        if isinstance(outward, dict):
            if prop["id"] in queued_ids:
                approval_info = {"status": "already_queued_today"}
            else:
                decision = require_or_queue(
                    action_type=outward["action_type"],
                    source="jarvis.autonomy",
                    description=outward["description"],
                    payload={**outward.get("payload", {}), "proposal_id": prop["id"], "prep_file": str(prep_path)},
                    match_key="proposal_id",
                    cfg=config,
                )
                if decision.approved:
                    approval_info = {"status": "approved_ready", "approved_file": str(decision.approved_file)}
                else:
                    queued_ids.add(prop["id"])
                    newly_queued_approvals += 1
                    approval_info = {"status": "pending_approval", "pending_file": str(decision.pending_file)}

        completed_items.append(
            {
                "id": prop["id"],
                "title": prop["title"],
                "revenue_channel": prop["revenue_channel"],
                "why": prop["why"],
                "prep_file": str(prep_path),
                "approval": approval_info,
            }
        )

    plan_record = {
        "date": date_iso,
        "generated_at": now.isoformat(timespec="seconds"),
        "source": source,
        "ram_available_mb": ram["available_mb"],
        "proposals": completed_items,
        "newly_queued_approvals": newly_queued_approvals,
    }
    daily_path = get_path(config, "data_dir") / f"daily_income_plan_{date_compact}.json"
    daily_path.write_text(json.dumps(plan_record, indent=2), encoding="utf-8")

    state["last_run_date"] = date_iso
    state["last_plan_file"] = str(daily_path)
    state["last_source"] = source
    state["last_proposals"] = [{"title": p["title"], "channel": p["revenue_channel"], "prep_file": p["prep_file"]} for p in completed_items]
    state["queued_proposal_ids"] = sorted(queued_ids)[-60:]
    _save_autonomy_state(state, config)

    # Record today's focus into Second Brain wiki
    memory_summary = "\n".join(f"{i}. {p['title']} ({p['revenue_channel']})" for i, p in enumerate(completed_items, 1))
    memory.remember(
        title=f"Daily Income Plan {date_iso}",
        content=f"Source: {source}\n\nTop actions:\n{memory_summary}",
        tags=["autonomy", "income", "daily"],
        category="Goals",
        source="jarvis.autonomy",
        volatility="scheduled",
        log_action=False,
    )

    append_action(
        action="daily_autonomy",
        risk_level="safe_local",
        status="ok",
        detail={"date": date_iso, "source": source, "proposals": len(completed_items), "queued_approvals": newly_queued_approvals},
        cfg=config,
    )
    logger.info("Daily autonomy completed (%s): %d proposals, %d newly queued approvals", source, len(completed_items), newly_queued_approvals)
    return plan_record


def get_digest_autonomy_lines(cfg: dict[str, Any] | None = None) -> list[str]:
    config = cfg or load_config()
    state = _load_autonomy_state(config)
    proposals = state.get("last_proposals") or []
    if not proposals:
        return ["- Daily income loop has not run yet (`python3 -m jarvis.autonomy --run`)."]
    lines = [f"- Last run: {state.get('last_run_date')} ({state.get('last_source', 'unknown')}):"]
    for idx, item in enumerate(proposals, start=1):
        lines.append(f"  {idx}. {item.get('title')} [{item.get('channel')}]")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis daily income autonomy loop")
    parser.add_argument("--run", action="store_true", help="Run daily goal review, prep drafts, and queue approvals")
    parser.add_argument("--list-goals", action="store_true", help="Print active goals from data/goals.json")
    parser.add_argument("--add-goal", type=str, help="Add a new goal to data/goals.json")
    parser.add_argument("--channel", type=str, default="Custom Income", help="Channel for --add-goal")
    parser.add_argument("--priority", type=int, default=2, help="Priority for --add-goal (1=highest)")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.list_goals:
        print(json.dumps(load_goals(cfg), indent=2))
        return 0
    if args.add_goal:
        print(json.dumps(add_goal(args.add_goal, channel=args.channel, priority=args.priority, cfg=cfg), indent=2))
        return 0

    try:
        if args.run:
            out = run_daily_autonomy(cfg)
            print(json.dumps(out, indent=2))
            return 0
    except KillSwitchActiveError as exc:
        print(json.dumps({"status": "halted", "error": str(exc)}, indent=2))
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

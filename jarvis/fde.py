"""FDE readiness tracker: events, gates, and next-action logic."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

from jarvis.config import get_path, load_config
from jarvis.safety import redact_text


def _data_dir(cfg):
    return get_path(cfg, "data_dir")


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_events(cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    data = _load_json(_data_dir(cfg) / "fde_events.json", {"events": []})
    events = data.get("events", [])
    events.sort(key=lambda e: e.get("date_start", ""))
    return events


def load_gates(cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    data = _load_json(_data_dir(cfg) / "fde_gates.json", {"gates": []})
    return data.get("gates", [])


def days_until(event: dict, today: date | None = None) -> int | None:
    today = today or date.today()
    try:
        d = datetime.strptime(event["date_start"], "%Y-%m-%d").date()
    except (KeyError, ValueError):
        return None
    return (d - today).days


def gate_status(gate: dict) -> str:
    return gate.get("status", "not_started")


def blocking_gates_for(event: dict, gates: list[dict]) -> list[dict]:
    event_id = event.get("id")
    return [g for g in gates if event_id in g.get("blocking", []) and gate_status(g) != "done"]


def event_readiness(event: dict, gates: list[dict], today: date | None = None) -> dict:
    days = days_until(event, today=today)
    blockers = blocking_gates_for(event, gates)
    return {
        "event": event,
        "days_until": days,
        "blocking_gates": blockers,
        "ready_to_register": len(blockers) == 0 and days is not None and days > 0,
    }


def next_action(events: list[dict], gates: list[dict], today: date | None = None) -> dict:
    """Priority: (1) register near ready, (2) unblock near event, (3) unblock any event, (4) prep far."""
    today = today or date.today()
    rows = [event_readiness(e, gates, today=today) for e in events]
    rows = [r for r in rows if r["days_until"] is not None and r["days_until"] > 0]

    near = [r for r in rows if r["days_until"] <= 21 and r["ready_to_register"]]
    if near:
        r = min(near, key=lambda x: x["days_until"])
        return {
            "priority": 1,
            "text": f"Register for {r['event']['name']} (in {r['days_until']}d)",
            "event_id": r["event"].get("id"),
            "url": r["event"].get("url", ""),
        }

    near_blocked = [r for r in rows if r["days_until"] <= 21 and r["blocking_gates"]]
    if near_blocked:
        r = min(near_blocked, key=lambda x: x["days_until"])
        gate = r["blocking_gates"][0]
        return {
            "priority": 2,
            "text": f"Unblock {r['event']['name']} (in {r['days_until']}d): {gate['name']}",
            "event_id": r["event"].get("id"),
            "gate_id": gate.get("id"),
            "action": gate.get("action", ""),
        }

    blocking = [g for g in gates if gate_status(g) != "done" and g.get("blocking")]
    if blocking:
        g = blocking[0]
        return {
            "priority": 3,
            "text": f"Unblock future events: {g['name']}",
            "gate_id": g.get("id"),
            "action": g.get("action", ""),
        }

    if rows:
        r = min(rows, key=lambda x: x["days_until"])
        return {"priority": 4, "text": f"Prep for {r['event']['name']} (in {r['days_until']}d)", "event_id": r["event"].get("id")}

    return {"priority": 99, "text": "No upcoming FDE events in window"}


def format_fde_status(cfg: dict | None = None, today: date | None = None) -> str:
    action = next_action(load_events(cfg), load_gates(cfg), today=today)
    return f"FDE: {action['text']}"


def format_fde_full(cfg: dict | None = None, today: date | None = None) -> str:
    events = load_events(cfg)
    gates = load_gates(cfg)
    today = today or date.today()
    lines = ["=== FDE READINESS ===", "", "Gates:"]
    markers = {"done": "[x]", "in_progress": "[~]", "not_started": "[ ]", "blocked": "[!]"}
    for g in gates:
        status = gate_status(g)
        marker = markers.get(status, "[?]")
        blocks = ", ".join(g.get("blocking", [])) or "none"
        lines.append(f"  {marker} {g.get('name')} ({status}) - blocks: {blocks}")
    lines.extend(["", "Events (sorted by date):"])
    for e in events:
        r = event_readiness(e, gates, today=today)
        days = r["days_until"]
        if days is None or days < 0:
            continue
        tag = "READY" if r["ready_to_register"] else ("BLOCKED" if r["blocking_gates"] else "far")
        lines.append(f"  {e['date_start']}  +{days:>4}d  [{tag:>7}]  {e['name']}")
    lines.extend(["", f"NEXT: {next_action(events, gates, today=today)['text']}"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse, sys as _sys
    parser = argparse.ArgumentParser(prog="jarvis-fde", description="FDE readiness tracker")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="Single-line status")
    sub.add_parser("full", help="Full readiness report")
    sub.add_parser("next", help="Only next action")
    sub.add_parser("events", help="List events")
    sub.add_parser("gates", help="List gates")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.cmd == "events":
        for e in load_events(cfg):
            print(f"{e['date_start']}  {e['name']}")
        return 0
    if args.cmd == "gates":
        for g in load_gates(cfg):
            print(f"[{gate_status(g):<11}] {g['name']}")
        return 0
    if args.cmd == "next":
        print(next_action(load_events(cfg), load_gates(cfg))["text"])
        return 0
    if args.cmd == "full":
        print(format_fde_full(cfg))
        return 0
    print(format_fde_status(cfg))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

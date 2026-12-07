"""SQLite money, campaign, clip, and submission ledger for Jarvis (stdlib only)."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import redact_text, sanitize_record

VALID_CAMPAIGN_STATUSES = ("open", "closed", "unknown")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    name TEXT NOT NULL,
    rate_per_1k_views REAL NOT NULL DEFAULT 0.0,
    cap REAL,
    budget_remaining REAL,
    deadline TEXT,
    submission_window_minutes INTEGER,
    required_hashtags TEXT NOT NULL DEFAULT '',
    required_disclosure TEXT NOT NULL DEFAULT '',
    audience_rule TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'unknown')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    campaign_id TEXT,
    clip_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'attached' CHECK (status IN ('attached', 'submitted', 'paid', 'rejected')),
    attached_at TEXT NOT NULL,
    submission_link TEXT,
    submitted_at TEXT,
    proof_path TEXT,
    payout_amount REAL DEFAULT 0.0,
    paid_at TEXT,
    FOREIGN KEY (campaign_id) REFERENCES campaigns(id)
);
"""


def _ensure_nullable_clip_campaign(conn: sqlite3.Connection) -> None:
    """Migrate legacy clips tables where campaign_id was NOT NULL to allow standalone finished clips."""
    cols = conn.execute("PRAGMA table_info(clips)").fetchall()
    camp_col = next((c for c in cols if c["name"] == "campaign_id"), None)
    if camp_col is None or int(camp_col["notnull"]) == 0:
        return
    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        conn.executescript(
            """
            BEGIN;
            CREATE TABLE clips_migrated (
                id TEXT PRIMARY KEY,
                campaign_id TEXT,
                clip_path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'attached' CHECK (status IN ('attached', 'submitted', 'paid', 'rejected')),
                attached_at TEXT NOT NULL,
                submission_link TEXT,
                submitted_at TEXT,
                proof_path TEXT,
                payout_amount REAL DEFAULT 0.0,
                paid_at TEXT,
                FOREIGN KEY (campaign_id) REFERENCES campaigns(id)
            );
            INSERT INTO clips_migrated (
                id, campaign_id, clip_path, status, attached_at,
                submission_link, submitted_at, proof_path, payout_amount, paid_at
            )
            SELECT
                id, campaign_id, clip_path, status, attached_at,
                submission_link, submitted_at, proof_path, payout_amount, paid_at
            FROM clips;
            DROP TABLE clips;
            ALTER TABLE clips_migrated RENAME TO clips;
            COMMIT;
            """
        )
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")


def resolve_db_path(
    cfg: dict[str, Any] | None = None,
    *,
    db_path: Path | str | None = None,
) -> Path:
    """Resolve data/money.db inside configured jarvis data_dir."""
    if db_path is not None:
        return Path(db_path).expanduser()
    config = cfg or load_config()
    ensure_runtime_dirs(config)
    return get_path(config, "data_dir") / "money.db"


def _connect(
    cfg: dict[str, Any] | None = None,
    *,
    db_path: Path | str | None = None,
) -> sqlite3.Connection:
    path = resolve_db_path(cfg, db_path=db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(_SCHEMA_SQL)
    _ensure_nullable_clip_campaign(conn)
    return conn


def _utc_now(now_dt: datetime | None = None) -> datetime:
    if now_dt is None:
        return datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        return now_dt.replace(tzinfo=timezone.utc)
    return now_dt.astimezone(timezone.utc)


def _parse_dt(raw: str | None) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            # Date-only deadlines expire at end of that UTC day (23:59:59).
            return datetime.strptime(text, "%Y-%m-%d").replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        except ValueError:
            return None
    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def add_campaign(
    *,
    platform: str,
    name: str,
    rate_per_1k_views: float = 0.0,
    cap: float | None = None,
    budget_remaining: float | None = None,
    deadline: str | None = None,
    submission_window_minutes: int | None = None,
    required_hashtags: str = "",
    required_disclosure: str = "",
    audience_rule: str = "",
    status: str = "open",
    campaign_id: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create and persist a campaign record in data/money.db."""
    clean_platform = redact_text(str(platform or "").strip())
    clean_name = redact_text(str(name or "").strip())
    if not clean_platform:
        raise ValueError("Campaign platform must not be empty")
    if not clean_name:
        raise ValueError("Campaign name must not be empty")
    clean_status = str(status or "open").strip().lower()
    if clean_status not in VALID_CAMPAIGN_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_CAMPAIGN_STATUSES}")

    now = _utc_now()
    now_iso = now.isoformat()
    cid = (campaign_id or "").strip() or f"camp_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    clean_deadline = str(deadline).strip() if deadline else None

    with _connect(cfg, db_path=db_path) as conn:
        conn.execute(
            """
            INSERT INTO campaigns (
                id, platform, name, rate_per_1k_views, cap, budget_remaining,
                deadline, submission_window_minutes, required_hashtags,
                required_disclosure, audience_rule, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                clean_platform,
                clean_name,
                float(rate_per_1k_views),
                float(cap) if cap is not None else None,
                float(budget_remaining) if budget_remaining is not None else None,
                clean_deadline,
                int(submission_window_minutes) if submission_window_minutes is not None else None,
                redact_text(str(required_hashtags or "").strip()),
                redact_text(str(required_disclosure or "").strip()),
                redact_text(str(audience_rule or "").strip()),
                clean_status,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (cid,)).fetchone()
    return dict(row)


def list_campaigns(
    *,
    status: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return campaigns ordered newest first, optionally filtered by status."""
    with _connect(cfg, db_path=db_path) as conn:
        if status:
            clean_status = status.strip().lower()
            if clean_status not in VALID_CAMPAIGN_STATUSES:
                raise ValueError(f"Invalid status {status!r}; expected one of {VALID_CAMPAIGN_STATUSES}")
            rows = conn.execute(
                "SELECT * FROM campaigns WHERE status = ? ORDER BY created_at DESC",
                (clean_status,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM campaigns ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def show_campaign(
    campaign_id: str,
    *,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return one campaign along with its attached/submitted clips."""
    with _connect(cfg, db_path=db_path) as conn:
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if row is None:
            raise KeyError(f"Campaign {campaign_id!r} not found")
        clip_rows = conn.execute(
            "SELECT * FROM clips WHERE campaign_id = ? ORDER BY attached_at ASC",
            (campaign_id,),
        ).fetchall()
    result = dict(row)
    result["clips"] = [dict(c) for c in clip_rows]
    return result


def add_clip(
    campaign_id: str | None,
    clip_path: str | Path,
    *,
    clip_id: str | None = None,
    attached_at: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Attach a finished clip path to a campaign (or leave campaign_id NULL when standalone)."""
    raw_path = str(clip_path or "").strip()
    if not raw_path:
        raise ValueError("clip_path must not be empty")
    expanded_path = str(Path(os.path.expanduser(raw_path)))

    clean_camp_id = str(campaign_id).strip() if campaign_id is not None else ""
    db_camp_id: str | None = clean_camp_id or None

    now = _parse_dt(attached_at) or _utc_now()
    clip_uid = (clip_id or "").strip() or f"clip_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"

    with _connect(cfg, db_path=db_path) as conn:
        if db_camp_id is not None:
            camp = conn.execute("SELECT id FROM campaigns WHERE id = ?", (db_camp_id,)).fetchone()
            if camp is None:
                raise KeyError(f"Campaign {db_camp_id!r} not found")
        else:
            existing = conn.execute(
                "SELECT * FROM clips WHERE clip_path = ? AND campaign_id IS NULL LIMIT 1",
                (expanded_path,),
            ).fetchone()
            if existing is not None:
                return dict(existing)

        conn.execute(
            """
            INSERT INTO clips (id, campaign_id, clip_path, status, attached_at)
            VALUES (?, ?, ?, 'attached', ?)
            """,
            (clip_uid, db_camp_id, expanded_path, now.isoformat()),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_uid,)).fetchone()
    return dict(row)


def record_finished_clip(
    clip_path: str | Path,
    *,
    campaign_id: str | None = None,
    clip_id: str | None = None,
    attached_at: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Record a finished clip in data/money.db (with campaign_id=NULL when standalone)."""
    return add_clip(
        campaign_id,
        clip_path,
        clip_id=clip_id,
        attached_at=attached_at,
        cfg=cfg,
        db_path=db_path,
    )


def list_clips(
    campaign_id: str | None = None,
    *,
    unassigned_only: bool = False,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List recorded clips, optionally filtered by campaign_id or campaign_id IS NULL."""
    with _connect(cfg, db_path=db_path) as conn:
        if unassigned_only:
            rows = conn.execute(
                "SELECT * FROM clips WHERE campaign_id IS NULL ORDER BY attached_at DESC"
            ).fetchall()
        elif campaign_id is not None:
            rows = conn.execute(
                "SELECT * FROM clips WHERE campaign_id = ? ORDER BY attached_at DESC",
                (campaign_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM clips ORDER BY attached_at DESC").fetchall()
    return [dict(r) for r in rows]


def record_submission(
    target_id: str,
    *,
    submission_link: str,
    proof_path: str | Path | None = None,
    submitted_at: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Record submission link, timestamp, and proof file path, marking clip submitted."""
    clean_link = redact_text(str(submission_link or "").strip())
    if not clean_link:
        raise ValueError("submission_link must not be empty")
    clean_proof = str(Path(os.path.expanduser(str(proof_path).strip()))) if proof_path else None
    ts_iso = (_parse_dt(submitted_at) or _utc_now()).isoformat()

    with _connect(cfg, db_path=db_path) as conn:
        clip_row = conn.execute("SELECT * FROM clips WHERE id = ?", (target_id,)).fetchone()
        if clip_row is None:
            # Allow passing campaign_id to submit the earliest unsubmitted attached clip on that campaign.
            clip_row = conn.execute(
                """
                SELECT * FROM clips
                WHERE campaign_id = ? AND status = 'attached'
                ORDER BY attached_at ASC
                LIMIT 1
                """,
                (target_id,),
            ).fetchone()
        if clip_row is None:
            raise KeyError(f"Clip or unsubmitted campaign {target_id!r} not found")

        conn.execute(
            """
            UPDATE clips
            SET status = 'submitted',
                submission_link = ?,
                submitted_at = ?,
                proof_path = ?
            WHERE id = ?
            """,
            (clean_link, ts_iso, clean_proof, clip_row["id"]),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_row["id"],)).fetchone()
    return dict(updated)


def mark_paid(
    clip_id: str,
    *,
    payout_amount: float = 0.0,
    paid_at: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Mark a submitted clip as paid."""
    ts_iso = (_parse_dt(paid_at) or _utc_now()).isoformat()
    with _connect(cfg, db_path=db_path) as conn:
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        if row is None:
            raise KeyError(f"Clip {clip_id!r} not found")
        conn.execute(
            "UPDATE clips SET status = 'paid', payout_amount = ?, paid_at = ? WHERE id = ?",
            (float(payout_amount), ts_iso, clip_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return dict(updated)


def get_daily_summary(
    cfg: dict[str, Any] | None = None,
    *,
    db_path: Path | str | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Compute due today, submitted unpaid, and submission windows closing in <=24h."""
    now = _utc_now(now_dt)
    today_date = now.strftime("%Y-%m-%d")
    horizon = now + timedelta(hours=24)

    with _connect(cfg, db_path=db_path) as conn:
        campaigns = [dict(r) for r in conn.execute("SELECT * FROM campaigns ORDER BY created_at ASC").fetchall()]
        clips = [dict(r) for r in conn.execute("SELECT * FROM clips ORDER BY attached_at ASC").fetchall()]

    campaign_by_id = {c["id"]: c for c in campaigns}
    due_today: list[dict[str, Any]] = []
    closing_24h: list[dict[str, Any]] = []
    seen_closing_keys: set[str] = set()

    for camp in campaigns:
        if camp.get("status") != "open":
            continue
        raw_deadline = str(camp.get("deadline") or "").strip()
        dl_dt = _parse_dt(raw_deadline)
        is_due_date = raw_deadline.startswith(today_date) or (
            dl_dt is not None and dl_dt.strftime("%Y-%m-%d") == today_date
        )
        if is_due_date:
            due_today.append({"id": camp["id"], "name": camp["name"], "platform": camp["platform"], "deadline": raw_deadline})
        if dl_dt is not None and now <= dl_dt <= horizon:
            key = f"camp:{camp['id']}"
            seen_closing_keys.add(key)
            closing_24h.append(
                {
                    "type": "campaign_deadline",
                    "id": camp["id"],
                    "name": camp["name"],
                    "closes_at": dl_dt.isoformat(),
                }
            )

    submitted_unpaid: list[dict[str, Any]] = []
    for clip in clips:
        cid = clip.get("campaign_id")
        camp = campaign_by_id.get(cid, {}) if cid else {}
        camp_name = camp.get("name") or cid or "unassigned"
        if clip.get("status") == "submitted" and not clip.get("paid_at"):
            submitted_unpaid.append(
                {
                    "clip_id": clip["id"],
                    "campaign_id": clip["campaign_id"],
                    "campaign_name": camp_name,
                    "submission_link": clip.get("submission_link"),
                    "submitted_at": clip.get("submitted_at"),
                }
            )
        elif clip.get("status") == "attached" and camp.get("status") == "open":
            win_min = camp.get("submission_window_minutes")
            if win_min is not None and int(win_min) > 0:
                attached_dt = _parse_dt(clip.get("attached_at"))
                if attached_dt is not None:
                    win_end = attached_dt + timedelta(minutes=int(win_min))
                    if now <= win_end <= horizon:
                        closing_24h.append(
                            {
                                "type": "clip_window",
                                "id": clip["id"],
                                "campaign_id": clip["campaign_id"],
                                "name": f"{camp_name} ({clip['id']})",
                                "closes_at": win_end.isoformat(),
                            }
                        )

    return sanitize_record(
        {
            "date": today_date,
            "due_today": due_today,
            "submitted_unpaid": submitted_unpaid,
            "closing_24h": closing_24h,
        }
    )


def format_daily_line(summary: dict[str, Any]) -> str:
    """Render concise single-line daily summary required by report and status."""
    due = summary.get("due_today", [])
    unpaid = summary.get("submitted_unpaid", [])
    closing = summary.get("closing_24h", [])

    if not due and not unpaid and not closing:
        return "Money: nothing due today, 0 submitted unpaid, no submission windows closing in 24h."

    parts: list[str] = []
    if due:
        parts.append("due today=" + ", ".join(f"{d['name']} ({d['platform']})" for d in due))
    else:
        parts.append("due today=none")

    if unpaid:
        parts.append(
            f"submitted unpaid ({len(unpaid)})="
            + ", ".join(f"{u['clip_id']} [{u['campaign_name']}]" for u in unpaid)
        )
    else:
        parts.append("submitted unpaid=0")

    if closing:
        parts.append("closing <24h=" + ", ".join(f"{c['name']}@{c['closes_at']}" for c in closing))
    else:
        parts.append("closing <24h=none")

    return "Money: " + " | ".join(parts)


def daily_money_line(
    cfg: dict[str, Any] | None = None,
    *,
    db_path: Path | str | None = None,
    now_dt: datetime | None = None,
) -> str:
    """Compute and return the single daily money line."""
    return format_daily_line(get_daily_summary(cfg, db_path=db_path, now_dt=now_dt))


def get_proof_ladder(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read pipeline runs, campaign clips, posts, submissions, views, and payouts from ledgers."""
    from .campaign import resolve_campaigns_root
    from .posts import list_posts

    config = cfg or load_config()
    data_dir = get_path(config, "data_dir")
    campaigns_root = resolve_campaigns_root(config)
    batch_runs = sum(1 for p in data_dir.glob("clip_batch_manifest_*.json") if p.name != "clip_batch_manifest_latest.json")
    camp_files = list(campaigns_root.glob("*/clips.json")) if campaigns_root.is_dir() else []
    campaign_clips = 0
    for cf in camp_files:
        try:
            d = json.loads(cf.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                campaign_clips += int(d.get("ready_count") or sum(1 for c in (d.get("clips") or []) if isinstance(c, dict) and c.get("passed_rules")))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    db_camp_clips = submitted = paid = 0
    db_file = resolve_db_path(config)
    if db_file.is_file():
        with sqlite3.connect(f"file:{db_file}?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(campaign_id IS NOT NULL OR clip_path LIKE '%/campaigns/%'),0),"
                " COALESCE(SUM(status IN ('submitted','paid')),0), COALESCE(SUM(status='paid'),0) FROM clips"
            ).fetchone()
            db_camp_clips, submitted, paid = int(row[0]), int(row[1]), int(row[2])

    posts_info = list_posts(config)
    posted = sum(1 for p in posts_info["posts"] if str(p.get("status") or "posted") != "not_posted")
    views_counted = int(posts_info.get("total_views", 0))
    actions = ((posted, "post one clip"), (submitted, "submit one posted clip"), (views_counted, "record views on one posted clip"), (paid, "mark one submitted clip paid"))
    next_action = next((msg for val, msg in actions if val == 0), "post and submit next campaign clip")
    return {"pipeline_runs": batch_runs + len(camp_files), "real_campaign_clip_made": max(campaign_clips, db_camp_clips) > 0, "posted": posted, "submitted": submitted, "views_counted": views_counted, "paid": paid, "next_human_action": next_action}


def format_proof_ladder(ladder: dict[str, Any]) -> str:
    """Format the two-block Proof Ladder and NEXT HUMAN ACTION summary."""
    rows = [("pipeline runs", int(ladder.get("pipeline_runs", 0))), ("real campaign clip made", "yes" if ladder.get("real_campaign_clip_made") else "no"), ("posted", int(ladder.get("posted", 0))), ("submitted", int(ladder.get("submitted", 0))), ("views counted", int(ladder.get("views_counted", 0))), ("paid", int(ladder.get("paid", 0)))]
    return "\n".join(["Proof Ladder:", *(f"  - {k}: {v}" for k, v in rows), f"NEXT HUMAN ACTION: {ladder.get('next_human_action', 'post one clip')}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis SQLite campaign, clip, and submission ledger")
    sub = parser.add_subparsers(dest="cmd")

    # campaign {add|list|show}
    p_camp = sub.add_parser("campaign", help="Manage campaigns")
    camp_sub = p_camp.add_subparsers(dest="camp_cmd")

    p_c_add = camp_sub.add_parser("add", help="Add a campaign")
    p_c_add.add_argument("--id", dest="campaign_id", type=str, default=None)
    p_c_add.add_argument("--platform", type=str, required=True)
    p_c_add.add_argument("--name", type=str, required=True)
    p_c_add.add_argument("--rate-per-1k-views", "--rate", dest="rate", type=float, default=0.0)
    p_c_add.add_argument("--cap", type=float, default=None)
    p_c_add.add_argument("--budget-remaining", type=float, default=None)
    p_c_add.add_argument("--deadline", type=str, default=None)
    p_c_add.add_argument("--submission-window-minutes", "--window-minutes", dest="window_minutes", type=int, default=None)
    p_c_add.add_argument("--required-hashtags", "--hashtags", dest="hashtags", type=str, default="")
    p_c_add.add_argument("--required-disclosure", "--disclosure", dest="disclosure", type=str, default="")
    p_c_add.add_argument("--audience-rule", type=str, default="")
    p_c_add.add_argument("--status", type=str, choices=VALID_CAMPAIGN_STATUSES, default="open")

    p_c_list = camp_sub.add_parser("list", help="List campaigns")
    p_c_list.add_argument("--status", type=str, choices=VALID_CAMPAIGN_STATUSES, default=None)

    p_c_show = camp_sub.add_parser("show", help="Show campaign details and attached clips")
    p_c_show.add_argument("campaign_id", type=str)

    # clip add
    p_clip = sub.add_parser("clip", help="Manage campaign clips")
    clip_sub = p_clip.add_subparsers(dest="clip_cmd")
    p_clip_add = clip_sub.add_parser("add", help="Attach a clip file path to a campaign")
    p_clip_add.add_argument("campaign_id", type=str)
    p_clip_add.add_argument("clip_path", type=str)
    p_clip_add.add_argument("--id", dest="clip_id", type=str, default=None)

    # submit
    p_sub = sub.add_parser("submit", help="Record submission link, timestamp, proof path, and mark submitted")
    p_sub.add_argument("target_id", type=str, help="Clip ID (or campaign ID with attached clip)")
    p_sub.add_argument("--link", dest="submission_link", type=str, required=True, help="Submission URL")
    p_sub.add_argument("--proof", dest="proof_path", type=str, default=None, help="Proof screenshot/file path")
    p_sub.add_argument("--timestamp", "--ts", dest="submitted_at", type=str, default=None, help="ISO timestamp")

    # mark-paid
    p_paid = sub.add_parser("mark-paid", help="Mark a submitted clip as paid")
    p_paid.add_argument("clip_id", type=str)
    p_paid.add_argument("--amount", type=float, default=0.0)

    # status
    p_status = sub.add_parser("status", help="Print the daily money status line")
    p_status.add_argument("--json", action="store_true", help="Output structured JSON")

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.cmd == "campaign":
        if args.camp_cmd == "add":
            out = add_campaign(
                platform=args.platform,
                name=args.name,
                rate_per_1k_views=args.rate,
                cap=args.cap,
                budget_remaining=args.budget_remaining,
                deadline=args.deadline,
                submission_window_minutes=args.window_minutes,
                required_hashtags=args.hashtags,
                required_disclosure=args.disclosure,
                audience_rule=args.audience_rule,
                status=args.status,
                campaign_id=args.campaign_id,
                cfg=cfg,
            )
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        if args.camp_cmd == "show":
            print(json.dumps(show_campaign(args.campaign_id, cfg=cfg), indent=2, ensure_ascii=False))
            return 0
        print(json.dumps(list_campaigns(status=getattr(args, "status", None), cfg=cfg), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "clip" and args.clip_cmd == "add":
        out = add_clip(args.campaign_id, args.clip_path, clip_id=args.clip_id, cfg=cfg)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "submit":
        out = record_submission(
            args.target_id,
            submission_link=args.submission_link,
            proof_path=args.proof_path,
            submitted_at=args.submitted_at,
            cfg=cfg,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "mark-paid":
        out = mark_paid(args.clip_id, payout_amount=args.amount, cfg=cfg)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "status":
        summary = get_daily_summary(cfg)
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print(format_daily_line(summary))
        return 0

    print(daily_money_line(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

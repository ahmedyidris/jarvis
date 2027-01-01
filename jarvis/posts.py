"""Persistent posting & views tracker (`python -m jarvis.posts`)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
import json
import os
from pathlib import Path
from typing import Any, Iterator

from .config import get_path, load_config
from .safety import assert_not_stopped, redact_text, sanitize_record


def _now_local() -> datetime:
    return datetime.now().astimezone()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=_now_local().tzinfo)
    return dt


def default_posts_path(cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    return get_path(config, "data_dir") / "posts.json"


def _resolve_posts_path(
    cfg: dict[str, Any] | None = None,
    posts_path: str | Path | None = None,
) -> Path:
    if posts_path is not None:
        return Path(posts_path).expanduser()
    return default_posts_path(cfg)


@contextmanager
def _locked_posts_file(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        if fcntl is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _read_posts_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"next_id": 1, "posts": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"next_id": 1, "posts": []}
    if not isinstance(data, dict):
        return {"next_id": 1, "posts": []}
    posts = data.get("posts")
    if not isinstance(posts, list):
        posts = []
    next_id = data.get("next_id")
    if not isinstance(next_id, int) or next_id < 1:
        next_id = len(posts) + 1
    return {"next_id": next_id, "posts": posts}


def _write_posts_payload_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = sanitize_record(payload, preserve_home=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    raw = json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def latest_views(post: dict[str, Any]) -> int:
    """Return the latest recorded view count for a post (0 if none)."""
    entries = post.get("views")
    if not isinstance(entries, list) or not entries:
        return 0
    best_entry: dict[str, Any] | None = None
    best_dt: datetime | None = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        ts_raw = entry.get("date") or entry.get("ts") or ""
        parsed = _parse_iso(str(ts_raw))
        if best_entry is None or (parsed is not None and (best_dt is None or parsed >= best_dt)):
            best_entry = entry
            best_dt = parsed
    if best_entry is None:
        return 0
    val = best_entry.get("views")
    if val is None:
        val = best_entry.get("count", 0)
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def _match_post_index(posts: list[dict[str, Any]], post_id: str | int) -> int:
    target = str(post_id).strip()
    if not target:
        raise ValueError("post_id must not be empty")
    normalized = f"post_{target}" if target.isdigit() else target
    for idx, entry in enumerate(posts):
        entry_id = str(entry.get("id") or "").strip()
        if entry_id == target or entry_id.lower() == normalized.lower():
            return idx
    raise KeyError(f"Post not found: {post_id}")


def add_post(
    clip_file: str,
    platform: str,
    note: str = "",
    *,
    status: str = "posted",
    campaign: str | None = None,
    url: str = "",
    cfg: dict[str, Any] | None = None,
    posts_path: str | Path | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Record a tracked clip post in data/posts.json (posted or not_posted)."""
    config = cfg or load_config()
    assert_not_stopped(config, "jarvis.posts add")

    clip_raw = str(clip_file or "").strip()
    if not clip_raw:
        raise ValueError("clip_file must not be empty")
    platform_clean = " ".join(str(platform or "").split())
    if not platform_clean:
        raise ValueError("platform must not be empty")
    status_clean = str(status or "posted").strip()
    if status_clean not in ("posted", "not_posted"):
        raise ValueError(f"Unsupported post status: {status_clean}")

    clip_path_obj = Path(clip_raw).expanduser()
    clip_name = clip_path_obj.name or clip_raw
    note_clean = redact_text(" ".join(str(note or "").split()), preserve_home=True)
    url_clean = redact_text(str(url or "").strip(), preserve_home=True)
    clip_path_clean = redact_text(str(clip_path_obj), preserve_home=True)
    current = (now_dt or _now_local()).astimezone()

    target = _resolve_posts_path(config, posts_path)
    with _locked_posts_file(target):
        payload = _read_posts_payload(target)
        post_num = int(payload.get("next_id", len(payload["posts"]) + 1))
        entry: dict[str, Any] = {
            "id": f"post_{post_num}",
            "date": current.isoformat(timespec="seconds"),
            "platform": platform_clean,
            "clip": clip_name,
            "clip_path": clip_path_clean,
            "status": status_clean,
            "url": url_clean,
            "note": note_clean,
            "views": [],
        }
        if campaign:
            entry["campaign"] = " ".join(str(campaign).split())
        payload["posts"].append(entry)
        payload["next_id"] = post_num + 1
        _write_posts_payload_atomic(target, payload)
    return dict(entry)


def mark_posted(
    post_id: str | int,
    url: str = "",
    *,
    note: str | None = None,
    cfg: dict[str, Any] | None = None,
    posts_path: str | Path | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Mark a registered not_posted clip as posted (with its URL) atomically."""
    config = cfg or load_config()
    assert_not_stopped(config, "jarvis.posts posted")

    current = (now_dt or _now_local()).astimezone()
    url_clean = redact_text(str(url or "").strip(), preserve_home=True)
    target = _resolve_posts_path(config, posts_path)
    with _locked_posts_file(target):
        payload = _read_posts_payload(target)
        posts = payload["posts"]
        idx = _match_post_index(posts, post_id)
        entry = posts[idx]
        entry["status"] = "posted"
        entry["posted_at"] = current.isoformat(timespec="seconds")
        if url_clean:
            entry["url"] = url_clean
            if not str(entry.get("note") or "").strip():
                entry["note"] = url_clean
        if note is not None:
            entry["note"] = redact_text(" ".join(str(note).split()), preserve_home=True)
        _write_posts_payload_atomic(target, payload)
        return dict(entry)


def record_views(
    post_id: str | int,
    views: int,
    *,
    cfg: dict[str, Any] | None = None,
    posts_path: str | Path | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Append a timestamped view-count snapshot for an existing post."""
    config = cfg or load_config()
    assert_not_stopped(config, "jarvis.posts views")

    if isinstance(views, bool):
        raise ValueError("views must be an integer, not bool")
    view_count = int(views)
    if view_count < 0:
        raise ValueError("views must be >= 0")

    current = (now_dt or _now_local()).astimezone()
    target = _resolve_posts_path(config, posts_path)
    with _locked_posts_file(target):
        payload = _read_posts_payload(target)
        posts = payload["posts"]
        idx = _match_post_index(posts, post_id)
        entry = posts[idx]
        history = entry.get("views")
        if not isinstance(history, list):
            history = []
            entry["views"] = history
        history.append(
            {
                "date": current.isoformat(timespec="seconds"),
                "views": view_count,
            }
        )
        _write_posts_payload_atomic(target, payload)
        return dict(entry)


def list_posts(
    cfg: dict[str, Any] | None = None,
    *,
    posts_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load tracked posts and summarize total posts and total latest views."""
    config = cfg or load_config()
    target = _resolve_posts_path(config, posts_path)
    payload = _read_posts_payload(target)
    posts = [p for p in payload.get("posts", []) if isinstance(p, dict)]
    total_views = sum(latest_views(post) for post in posts)
    return {
        "posts": posts,
        "count": len(posts),
        "total_views": total_views,
        "path": str(target),
    }


def format_posts_list(listing: dict[str, Any]) -> str:
    """Format one line per post with its latest views, plus a Total line."""
    posts = listing.get("posts") or []
    lines: list[str] = []
    for post in posts:
        post_id = str(post.get("id") or "?")
        date_str = str(post.get("date") or "")[:10] or "unknown"
        platform = " ".join(str(post.get("platform") or "unknown").split())
        clip = " ".join(str(post.get("clip") or post.get("clip_path") or "unknown").split())
        note = " ".join(str(post.get("note") or "").split())
        url = " ".join(str(post.get("url") or "").split())
        post_status = str(post.get("status") or "posted")
        views = latest_views(post)
        line = f"{post_id} | {date_str} | {platform} | {clip} | views={views}"
        if post_status == "not_posted":
            line += " | not_posted"
        if url and url != note:
            line += f" | {url}"
        if note:
            line += f" | {note}"
        lines.append(line)
    count = int(listing.get("count", len(posts)))
    total_views = int(listing.get("total_views", 0))
    lines.append(f"Total: {count} posts, {total_views} views")
    return "\n".join(lines)


def weekly_summary(
    cfg: dict[str, Any] | None = None,
    *,
    days: int = 7,
    now_dt: datetime | None = None,
    posts_path: str | Path | None = None,
    print_output: bool = True,
) -> dict[str, Any]:
    """Compute (and optionally print) posts this week, total views, and best clip."""
    config = cfg or load_config()
    current = (now_dt or _now_local()).astimezone()
    cutoff = current - timedelta(days=max(1, int(days)))

    listing = list_posts(config, posts_path=posts_path)
    week_posts: list[dict[str, Any]] = []
    for post in listing["posts"]:
        if str(post.get("status") or "posted") == "not_posted":
            continue
        post_dt = _parse_iso(str(post.get("posted_at") or post.get("date") or ""))
        if post_dt is not None and cutoff <= post_dt <= current:
            week_posts.append(post)

    total_views = sum(latest_views(post) for post in week_posts)
    best_post: dict[str, Any] | None = None
    best_views = -1
    for post in week_posts:
        v = latest_views(post)
        if best_post is None or v > best_views:
            best_post = post
            best_views = v

    best_clip_info: dict[str, Any] | None = None
    if best_post is not None:
        best_clip_info = {
            "id": str(best_post.get("id") or ""),
            "clip": str(best_post.get("clip") or ""),
            "platform": str(best_post.get("platform") or ""),
            "views": best_views,
        }

    if best_clip_info is not None:
        best_line = (
            f"Best clip: {best_clip_info['clip']} "
            f"({best_clip_info['platform']}, {best_clip_info['views']} views, id={best_clip_info['id']})"
        )
    else:
        best_line = "Best clip: none"

    summary_lines = [
        f"Weekly posts summary (last {max(1, int(days))} days):",
        f"Posts this week: {len(week_posts)}",
        f"Total views: {total_views}",
        best_line,
    ]
    summary_text = "\n".join(summary_lines)
    if print_output:
        print(summary_text)

    return {
        "window_days": max(1, int(days)),
        "generated_at": current.isoformat(timespec="seconds"),
        "posts_this_week": len(week_posts),
        "total_views": total_views,
        "best_clip": best_clip_info,
        "summary_text": summary_text,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.posts",
        description="Track published clips, view snapshots, and weekly summaries.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--weekly", action="store_true", help="Print weekly posting summary")
    parser.add_argument("--days", type=int, default=7, help="Lookback window for weekly summary")

    subparsers = parser.add_subparsers(dest="command")

    add_p = subparsers.add_parser("add", help="Add a posted clip entry")
    add_p.add_argument("clip_file", help="Clip filename or path")
    add_p.add_argument("platform", help="Platform name (e.g. youtube, tiktok, instagram)")
    add_p.add_argument("note", nargs="*", default=[], help="Optional URL or note")

    views_p = subparsers.add_parser("views", help="Record a view snapshot for a post")
    views_p.add_argument("post_id", help="Post ID (e.g. post_1 or 1)")
    views_p.add_argument("count", type=int, help="Current view count")

    subparsers.add_parser("list", help="List tracked posts with latest views and total")

    posted_p = subparsers.add_parser("posted", help="Mark a registered clip as posted with URL")
    posted_p.add_argument("post_id", help="Post ID (e.g. post_1 or 1)")
    posted_p.add_argument("url", help="Published URL or note")

    weekly_p = subparsers.add_parser("weekly", help="Print weekly posting summary")
    weekly_p.add_argument("--days", type=int, default=7, help="Lookback window in days")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.weekly or args.command == "weekly":
        days = getattr(args, "days", 7)
        weekly_summary(cfg, days=days, print_output=True)
        return 0

    if args.command == "add":
        note_text = " ".join(args.note) if args.note else ""
        entry = add_post(args.clip_file, args.platform, note_text, cfg=cfg)
        print(
            f"Added {entry['id']}: {entry['platform']} | {entry['clip']} "
            f"({entry['date'][:10]})"
        )
        return 0

    if args.command == "views":
        entry = record_views(args.post_id, args.count, cfg=cfg)
        print(f"Updated {entry['id']}: views={latest_views(entry)} ({entry['clip']})")
        return 0

    if args.command == "list":
        print(format_posts_list(list_posts(cfg)))
        return 0

    if args.command == "posted":
        entry = mark_posted(args.post_id, args.url, cfg=cfg)
        print(f"Marked {entry['id']} posted: {entry.get('url') or entry['clip']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

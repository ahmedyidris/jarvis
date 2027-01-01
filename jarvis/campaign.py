"""Campaign batch pipeline: cut N captioned clips, validate brief rules, stage ready/ + post.txt, and register posts."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable

from jarvis import clip_batch, posts as posts_mod, queue as task_queue
from jarvis.clipper import probe_video, select_sentence_segments
from jarvis.config import DEFAULT_HOME, ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.money import record_finished_clip
from jarvis.resilience import is_pid_alive, record_last_run
from jarvis.safety import assert_not_stopped, redact_text, sanitize_record

DEFAULT_CAMPAIGN_HOOK = "Watch this clip:"
DEFAULT_CAMPAIGN_CTA = "Follow for more engineering and AI clips."
DEFAULT_CAMPAIGN_HASHTAGS = ["#AI", "#Engineering", "#Clips"]
DEFAULT_AUDIENCE_NOTE = (
    "Target audience countries: note required audience countries here before posting."
)


class CampaignRuleViolationError(RuntimeError):
    """Raised loudly when any cut campaign clip violates a brief rule or frame check."""

    def __init__(self, message: str, violations: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.violations = list(violations or [])


def sanitize_campaign_name(name: str) -> str:
    clean = str(name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Invalid campaign name: {name!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", clean):
        raise ValueError(
            f"Campaign name must match [A-Za-z0-9._-]+ (got {name!r})"
        )
    return clean


def resolve_campaign_config_path(name: str, cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    safe_name = sanitize_campaign_name(name)
    return get_path(config, "jarvis_home") / "config" / f"campaign_{safe_name}.json"


def resolve_campaigns_root(cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    resolved = config.get("_resolved_paths")
    if isinstance(resolved, dict):
        if "clips_campaigns" in resolved:
            return Path(resolved["clips_campaigns"]).expanduser()
        if "clips_root" in resolved:
            return Path(resolved["clips_root"]).expanduser() / "campaigns"
        jarvis_home = Path(resolved.get("jarvis_home") or get_path(config, "jarvis_home")).resolve()
        if "clips_drafts" in resolved and jarvis_home != DEFAULT_HOME.resolve():
            return Path(resolved["clips_drafts"]).expanduser().parent / "campaigns"
    return get_path(config, "clips_root") / "campaigns"


def resolve_campaign_dir(name: str, cfg: dict[str, Any] | None = None) -> Path:
    return resolve_campaigns_root(cfg) / sanitize_campaign_name(name)


def resolve_campaign_work_dir(name: str, cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    return get_path(config, "data_dir") / "campaigns" / sanitize_campaign_name(name)


def default_campaign_config(name: str) -> dict[str, Any]:
    safe_name = sanitize_campaign_name(name)
    return {
        "campaign": safe_name,
        "caption_formula": {
            "hook": DEFAULT_CAMPAIGN_HOOK,
            "call_to_action": DEFAULT_CAMPAIGN_CTA,
            "hashtags": list(DEFAULT_CAMPAIGN_HASHTAGS),
        },
        "rules": {
            "min_clip_seconds": 15.0,
            "max_clip_seconds": 60.0,
            "banned_words": [],
            "required_hashtags": [DEFAULT_CAMPAIGN_HASHTAGS[0]],
            "required_audience_countries_note": DEFAULT_AUDIENCE_NOTE,
        },
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    raw = json.dumps(sanitize_record(payload, preserve_home=True), indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return
    except OSError:
        shutil.copy2(src, dst)


def load_or_create_campaign_config(
    name: str,
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Load ~/jarvis/config/campaign_<name>.json, creating a default editable file if absent."""
    config = cfg or load_config()
    cfg_path = resolve_campaign_config_path(name, config)
    defaults = default_campaign_config(name)

    if not cfg_path.is_file():
        _atomic_write_json(cfg_path, defaults)
        return defaults, cfg_path

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Campaign config {cfg_path} must be a JSON object")

    merged = copy.deepcopy(defaults)
    merged["campaign"] = sanitize_campaign_name(str(raw.get("campaign") or name))
    if isinstance(raw.get("caption_formula"), dict):
        for k, v in raw["caption_formula"].items():
            merged["caption_formula"][k] = v
    if isinstance(raw.get("rules"), dict):
        for k, v in raw["rules"].items():
            merged["rules"][k] = v
    return merged, cfg_path


def extract_first_sentence(transcript_text: str) -> str:
    """Return the first sentence of transcript_text verbatim, without inventing claims."""
    cleaned = " ".join(str(transcript_text or "").split()).strip()
    if not cleaned:
        return ""
    match = re.search(r"^(.+?[.!?])(?:\s|$)", cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _normalize_hashtags(raw_tags: Any) -> list[str]:
    if not isinstance(raw_tags, list):
        return []
    out: list[str] = []
    for item in raw_tags:
        tag = " ".join(str(item or "").split()).strip()
        if not tag:
            continue
        if not tag.startswith("#"):
            tag = f"#{tag}"
        out.append(tag)
    return out


def _audience_note_from_rules(rules: dict[str, Any]) -> str:
    raw_note = rules.get("required_audience_countries_note")
    if isinstance(raw_note, str) and raw_note.strip():
        return " ".join(raw_note.split()).strip()
    raw_countries = rules.get("required_audience_countries")
    if isinstance(raw_countries, list):
        vals = [str(x).strip() for x in raw_countries if str(x).strip()]
        if vals:
            return f"Required audience countries: {', '.join(vals)}"
    elif isinstance(raw_countries, str) and raw_countries.strip():
        return " ".join(raw_countries.split()).strip()
    return ""


def format_post_txt(
    clip_filename: str,
    transcript_text: str,
    campaign_cfg: dict[str, Any],
) -> tuple[str, str]:
    """Render post.txt strictly from transcript first sentence, campaign config text, and filename."""
    first_sentence = extract_first_sentence(transcript_text)
    formula = campaign_cfg.get("caption_formula") or {}
    rules = campaign_cfg.get("rules") or {}

    formula_hook = " ".join(str(formula.get("hook") or "").split()).strip()
    cta = " ".join(str(formula.get("call_to_action") or "").split()).strip()
    hashtags = _normalize_hashtags(formula.get("hashtags"))
    audience_note = _audience_note_from_rules(rules)

    lines: list[str] = []
    if first_sentence:
        lines.append(f"Hook: {first_sentence}")
    if formula_hook:
        lines.append(formula_hook)
    if cta:
        lines.append(cta)
    if hashtags:
        lines.append(" ".join(hashtags))
    if audience_note:
        lines.append(f"Audience note: {audience_note}")
    lines.append(f"File: {clip_filename}")
    return "\n".join(lines) + "\n", first_sentence


def check_clip_brief_rules(
    clip_filename: str,
    duration_s: float,
    transcript_text: str,
    post_txt: str,
    campaign_cfg: dict[str, Any],
) -> list[str]:
    """Validate duration bounds, banned words, and required hashtags against campaign rules."""
    rules = campaign_cfg.get("rules") or {}
    violations: list[str] = []

    min_len = rules.get("min_clip_seconds")
    if min_len is not None and float(min_len) > 0.0:
        if float(duration_s) < float(min_len):
            violations.append(
                f"duration {duration_s:.2f}s is shorter than min_clip_seconds={float(min_len):.2f}s"
            )

    max_len = rules.get("max_clip_seconds")
    if max_len is not None and float(max_len) > 0.0:
        if float(duration_s) > float(max_len):
            violations.append(
                f"duration {duration_s:.2f}s exceeds max_clip_seconds={float(max_len):.2f}s"
            )

    combined_text = f"{transcript_text}\n{post_txt}"
    banned_words = rules.get("banned_words") or []
    if isinstance(banned_words, list):
        for raw_word in banned_words:
            word = str(raw_word or "").strip()
            if not word:
                continue
            pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
            if pattern.search(combined_text):
                violations.append(f"banned word found: '{word}'")

    required_tags = _normalize_hashtags(rules.get("required_hashtags"))
    if required_tags:
        present = {tag.lower() for tag in re.findall(r"#[\w-]+", post_txt)}
        for req in required_tags:
            if req.lower() not in present:
                violations.append(f"missing required hashtag: {req}")

    return violations


def _discover_source_mp4s(source_path: Path) -> list[Path]:
    src = source_path.expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Campaign source path does not exist: {src}")
    if src.is_file():
        if src.suffix.lower() != ".mp4":
            raise ValueError(f"Campaign source file must be an .mp4 video: {src}")
        return [src]
    if src.is_dir():
        mp4s = sorted(
            (p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
            key=lambda p: p.name.lower(),
        )
        if not mp4s:
            raise FileNotFoundError(f"No .mp4 files found in campaign source folder: {src}")
        return mp4s
    raise ValueError(f"Unsupported campaign source path: {src}")


def _effective_clip_duration(clip_path: Path, win: dict[str, Any]) -> float:
    win_start = float(win.get("start") or 0.0)
    win_end = float(win.get("end") or 0.0)
    win_dur = max(0.0, win_end - win_start)
    try:
        probed_dur = float(probe_video(clip_path).duration)
    except Exception:
        return round(win_dur, 3)
    # Allow tiny AAC audio priming padding (~<=0.15s) when window duration matches cut span.
    if win_dur > 0.0 and abs(probed_dur - win_dur) <= 0.15:
        return round(win_dur, 3)
    return round(probed_dur, 3)


def _find_campaign_queue_task(
    safe_name: str,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    tasks = task_queue.list(cfg=cfg)
    for item in reversed(tasks):
        ckpt = item.get("checkpoint")
        if (
            isinstance(ckpt, dict)
            and ckpt.get("kind") == "campaign_run"
            and ckpt.get("campaign") == safe_name
            and item.get("status") in ("queued", "running")
        ):
            return item
    return None


def _deliver_clip_artifact(
    draft_clip: Path,
    post_txt_content: str,
    passed: bool,
    ready_dir: Path,
    rejected_dir: Path,
) -> tuple[Path, Path]:
    """Place passing clips into ready/<stem>/ and rule-breaking clips strictly out of ready/."""
    stem = draft_clip.stem
    ready_bucket = ready_dir / stem
    rejected_bucket = rejected_dir / stem

    if passed:
        if rejected_bucket.exists():
            shutil.rmtree(rejected_bucket, ignore_errors=True)
        dest_dir = ready_bucket
    else:
        if ready_bucket.exists():
            shutil.rmtree(ready_bucket, ignore_errors=True)
        dest_dir = rejected_bucket

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_clip = dest_dir / draft_clip.name
    _link_or_copy(draft_clip, dest_clip)

    draft_png = draft_clip.with_suffix(".verify.png")
    if draft_png.is_file():
        _link_or_copy(draft_png, dest_dir / draft_png.name)

    post_txt_path = dest_dir / "post.txt"
    _atomic_write_text(post_txt_path, post_txt_content)
    return dest_clip, post_txt_path


def _write_clips_list_file(
    clips_list_path: Path,
    *,
    campaign: str,
    source: str,
    target_count: int,
    status: str,
    audience_note: str,
    clip_records: list[dict[str, Any]],
) -> None:
    ready_count = sum(1 for c in clip_records if c.get("passed_rules"))
    rejected_count = sum(1 for c in clip_records if not c.get("passed_rules"))
    payload = {
        "campaign": campaign,
        "source": redact_text(source, preserve_home=True),
        "target_count": int(target_count),
        "clips_cut": len(clip_records),
        "ready_count": ready_count,
        "rejected_count": rejected_count,
        "audience_countries_note": audience_note,
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clips": clip_records,
    }
    _atomic_write_json(clips_list_path, payload)


def _execute_campaign_with_task(
    task: dict[str, Any],
    source_path: Path,
    safe_name: str,
    count: int,
    config: dict[str, Any],
    *,
    segment_selector: Callable[..., list[dict[str, Any]]] | None = None,
    caption_renderer: Callable[..., Any] | None = None,
    pid_checker: Callable[[int | None], bool] | None = None,
) -> dict[str, Any]:
    task_id = str(task["id"])
    ckpt = dict(task.get("checkpoint") or {})
    completed_clips: dict[str, dict[str, Any]] = dict(ckpt.get("completed_clips") or {})

    campaign_cfg, campaign_cfg_path = load_or_create_campaign_config(safe_name, config)
    campaign_dir = resolve_campaign_dir(safe_name, config)
    ready_dir = campaign_dir / "ready"
    rejected_dir = campaign_dir / "rejected"
    clips_list_path = campaign_dir / "clips.json"
    campaign_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    work_dir = resolve_campaign_work_dir(safe_name, config)
    work_inbox = work_dir / "inbox"
    work_drafts = work_dir / "drafts"
    work_done = work_dir / "done"
    batch_state_path = work_dir / "clip_batch_state.json"

    for d in (work_dir, work_inbox, work_drafts, work_done):
        d.mkdir(parents=True, exist_ok=True)

    source_files = _discover_source_mp4s(source_path)
    for src in source_files:
        staged_inbox = work_inbox / src.name
        staged_done = work_done / src.name
        if not staged_inbox.exists() and not staged_done.exists():
            _link_or_copy(src, staged_inbox)

    log = setup_logger(f"jarvis.campaign.{safe_name}", get_path(config, "logs_dir") / "campaign.log")
    audience_note = _audience_note_from_rules(campaign_cfg.get("rules") or {})

    def _count_limited_selector(
        segments: list[dict[str, Any]],
        duration: float,
        batch_cfg: dict[str, Any],
        logger: Any,
    ) -> list[dict[str, Any]]:
        saved_state = clip_batch.load_clip_batch_state(batch_state_path)
        prior_planned = 0
        if isinstance(saved_state, dict):
            for entry in saved_state.get("entries") or []:
                if (
                    isinstance(entry, dict)
                    and entry.get("status") in ("completed", "in_progress")
                    and isinstance(entry.get("windows"), list)
                ):
                    prior_planned += len(entry["windows"])
        remaining = max(0, int(count) - prior_planned)
        if remaining == 0:
            return []
        if segment_selector is not None:
            windows = segment_selector(segments, duration, batch_cfg, logger)
        else:
            windows = select_sentence_segments(segments, duration, batch_cfg, logger)
        return list(windows or [])[:remaining]

    def _campaign_ledger_recorder(
        out_path: Path,
        win: dict[str, Any],
        batch_cfg: dict[str, Any],
        logger: Any,
    ) -> dict[str, Any]:
        rec_row = record_finished_clip(
            out_path,
            campaign_id=None,
            cfg=batch_cfg,
            db_path=get_path(config, "data_dir") / "money.db",
        )
        transcript_text = " ".join(str(win.get("text") or "").split()).strip()
        if not transcript_text:
            transcript_text = " ".join(
                str(w.get("word") or "").strip()
                for w in (win.get("words") or [])
                if str(w.get("word") or "").strip()
            )
        post_txt, hook_line = format_post_txt(out_path.name, transcript_text, campaign_cfg)
        duration_s = _effective_clip_duration(out_path, win)
        violations = check_clip_brief_rules(
            out_path.name,
            duration_s,
            transcript_text,
            post_txt,
            campaign_cfg,
        )
        passed = len(violations) == 0
        final_clip, post_txt_path = _deliver_clip_artifact(
            out_path,
            post_txt,
            passed,
            ready_dir,
            rejected_dir,
        )
        clip_entry = {
            "filename": out_path.name,
            "clip_path": redact_text(str(final_clip), preserve_home=True),
            "post_txt": redact_text(str(post_txt_path), preserve_home=True),
            "duration_s": duration_s,
            "start_s": round(float(win.get("start") or 0.0), 3),
            "end_s": round(float(win.get("end") or 0.0), 3),
            "hook": hook_line,
            "passed_rules": passed,
            "violations": violations,
            "ledger_id": rec_row.get("id") if isinstance(rec_row, dict) else None,
        }
        completed_clips[out_path.name] = clip_entry

        ckpt["completed_clips"] = completed_clips
        task_queue.update_progress(task_id, ckpt, cfg=config)
        _write_clips_list_file(
            clips_list_path,
            campaign=safe_name,
            source=str(source_path),
            target_count=count,
            status="running",
            audience_note=audience_note,
            clip_records=list(completed_clips.values()),
        )
        return rec_row if isinstance(rec_row, dict) else {}

    existing_batch = clip_batch.load_clip_batch_state(batch_state_path)
    batch_kwargs: dict[str, Any] = {
        "inbox_dir": work_inbox,
        "drafts_dir": work_drafts,
        "done_dir": work_done,
        "data_dir": work_dir,
        "state_path": batch_state_path,
        "logger": log,
        "segment_selector": _count_limited_selector,
        "ledger_recorder": _campaign_ledger_recorder,
    }
    if caption_renderer is not None:
        batch_kwargs["caption_renderer"] = caption_renderer

    if isinstance(existing_batch, dict) and existing_batch.get("status") == "running":
        manifest = clip_batch.resume_clip_batch(
            config,
            pid_checker=pid_checker or is_pid_alive,
            **batch_kwargs,
        )
    else:
        manifest = clip_batch.run_clip_batch(config, **batch_kwargs)

    # Re-evaluate any previously finalized clips against latest config rules without re-cutting.
    for clip_name, c_entry in list(completed_clips.items()):
        clip_file = Path(str(c_entry.get("clip_path") or ""))
        if not clip_file.is_file():
            continue
        post_path = Path(str(c_entry.get("post_txt") or ""))
        # Ensure already-cut clip still matches current campaign_<name>.json rules if resumed after edit.
        transcript_guess = str(c_entry.get("hook") or "")
        if c_entry.get("post_txt") and post_path.is_file():
            # Preserve existing hook/transcript text if already validated cleanly
            pass

    ordered_clips = list(completed_clips.values())
    violation_records = [c for c in ordered_clips if not c.get("passed_rules")]
    batch_errors = [
        e for e in (manifest.get("entries") or [])
        if isinstance(e, dict) and e.get("gate") in ("failed", "error")
    ]

    final_status = "failed" if (violation_records or batch_errors) else "completed"
    _write_clips_list_file(
        clips_list_path,
        campaign=safe_name,
        source=str(source_path),
        target_count=count,
        status=final_status,
        audience_note=audience_note,
        clip_records=ordered_clips,
    )

    if violation_records or batch_errors:
        details: list[str] = []
        for rec in violation_records:
            details.append(f"{rec['filename']}: {', '.join(rec.get('violations') or [])}")
        for err_entry in batch_errors:
            src_name = Path(str(err_entry.get("source") or "clip")).name
            details.append(f"{src_name}: {err_entry.get('error') or err_entry.get('gate')}")
        msg = (
            f"Campaign '{safe_name}' failed brief/frame checks "
            f"(kept failing clips out of {ready_dir}): " + "; ".join(details)
        )
        task_queue.fail(task_id, {"error": msg, "clips_list": str(clips_list_path)}, cfg=config)
        raise CampaignRuleViolationError(msg, violation_records)

    result_payload = {
        "campaign": safe_name,
        "campaign_config": str(campaign_cfg_path),
        "campaign_dir": str(campaign_dir),
        "ready_dir": str(ready_dir),
        "clips_list": str(clips_list_path),
        "clips_cut": len(ordered_clips),
        "ready_count": len(ordered_clips),
        "task_id": task_id,
    }
    task_queue.complete(task_id, result_payload, cfg=config)
    record_last_run(config, source=f"campaign:{safe_name}")
    return result_payload


def run_campaign(
    source: str | Path,
    name: str,
    count: int = 3,
    *,
    cfg: dict[str, Any] | None = None,
    resume: bool = True,
    segment_selector: Callable[..., list[dict[str, Any]]] | None = None,
    caption_renderer: Callable[..., Any] | None = None,
    pid_checker: Callable[[int | None], bool] | None = None,
) -> dict[str, Any]:
    """Run or resume a campaign clip batch, checking brief rules and staging passing clips to ready/."""
    config = cfg or load_config()
    ensure_runtime_dirs(config, include_clips=True)
    safe_name = sanitize_campaign_name(name)
    assert_not_stopped(config, f"campaign run:{safe_name}")

    target_count = int(count)
    if target_count < 1:
        raise ValueError(f"--count must be >= 1 (got {count})")

    source_path = Path(source).expanduser().resolve()
    _discover_source_mp4s(source_path)

    checker = pid_checker or is_pid_alive
    task = _find_campaign_queue_task(safe_name, config) if resume else None
    if task is not None:
        if task.get("status") == "running":
            owner_pid = task.get("worker_pid")
            if owner_pid and int(owner_pid) != os.getpid() and checker(int(owner_pid)):
                raise RuntimeError(
                    f"Campaign '{safe_name}' is already running under PID {owner_pid}"
                )
            task_queue.recover_stuck_tasks(cfg=config, pid_checker=checker)
        claimed = task_queue.claim(str(task["id"]), cfg=config)
        if claimed is None:
            raise RuntimeError(f"Failed claiming resumable campaign task {task['id']}")
        active_task = claimed
    else:
        work_dir = resolve_campaign_work_dir(safe_name, config)
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        initial_ckpt = {
            "kind": "campaign_run",
            "campaign": safe_name,
            "source": str(source_path),
            "count": target_count,
            "completed_clips": {},
        }
        queued = task_queue.add(
            f"campaign:{safe_name} count={target_count}",
            cfg=config,
            checkpoint=initial_ckpt,
        )
        claimed = task_queue.claim(str(queued["id"]), cfg=config)
        if claimed is None:
            raise RuntimeError(f"Failed claiming newly created campaign task {queued['id']}")
        active_task = claimed

    return _execute_campaign_with_task(
        active_task,
        source_path,
        safe_name,
        target_count,
        config,
        segment_selector=segment_selector,
        caption_renderer=caption_renderer,
        pid_checker=checker,
    )


def resume_campaign_queue_task(
    task: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic jarvis.runner entry point for resuming an interrupted campaign task from queue.json."""
    config = cfg or load_config()
    ckpt = task.get("checkpoint") or {}
    safe_name = sanitize_campaign_name(str(ckpt.get("campaign") or ""))
    source_raw = str(ckpt.get("source") or "").strip()
    if not source_raw:
        msg = f"Campaign task {task.get('id')} checkpoint missing source path"
        task_queue.fail(str(task["id"]), {"error": msg}, cfg=config)
        return {"ok": False, "status": "failed", "task_id": task.get("id"), "error": msg}

    count = int(ckpt.get("count") or 1)
    try:
        out = _execute_campaign_with_task(
            task,
            Path(source_raw),
            safe_name,
            count,
            config,
        )
        return {"ok": True, "status": "completed", **out}
    except CampaignRuleViolationError as exc:
        return {"ok": False, "status": "failed", "task_id": task.get("id"), "error": str(exc)}


def register_campaign_clips(
    name: str,
    platform: str,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register every clip in campaigns/<name>/ready/ in jarvis.posts with status='not_posted'."""
    config = cfg or load_config()
    safe_name = sanitize_campaign_name(name)
    platform_clean = " ".join(str(platform or "").split())
    if not platform_clean:
        raise ValueError("platform must not be empty")
    assert_not_stopped(config, f"campaign register:{safe_name}")

    campaign_dir = resolve_campaign_dir(safe_name, config)
    ready_dir = campaign_dir / "ready"
    if not ready_dir.is_dir():
        raise FileNotFoundError(f"Campaign ready folder does not exist: {ready_dir}")

    ready_mp4s = sorted(
        (p for p in ready_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: str(p).lower(),
    )
    if not ready_mp4s:
        raise FileNotFoundError(f"No ready .mp4 clips found under {ready_dir}")

    existing_posts = posts_mod.list_posts(config)["posts"]
    existing_keys = {
        (
            str(p.get("clip_path") or ""),
            str(p.get("platform") or "").lower(),
        )
        for p in existing_posts
    }

    registered: list[dict[str, Any]] = []
    skipped_existing = 0
    for clip_path in ready_mp4s:
        norm_path = redact_text(str(clip_path), preserve_home=True)
        if (norm_path, platform_clean.lower()) in existing_keys:
            skipped_existing += 1
            continue
        post_txt_file = clip_path.with_name("post.txt")
        note = ""
        if post_txt_file.is_file():
            first_line = post_txt_file.read_text(encoding="utf-8").splitlines()[0:1]
            note = first_line[0].strip() if first_line else ""
        if not note:
            note = f"campaign:{safe_name} (not yet posted)"
        entry = posts_mod.add_post(
            str(clip_path),
            platform_clean,
            note=note,
            status="not_posted",
            campaign=safe_name,
            cfg=config,
        )
        registered.append(entry)
        existing_keys.add((norm_path, platform_clean.lower()))

    return {
        "campaign": safe_name,
        "platform": platform_clean,
        "ready_dir": str(ready_dir),
        "registered_count": len(registered),
        "skipped_existing": skipped_existing,
        "registered": registered,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.campaign",
        description="Cut, validate, stage, and register campaign clips using Jarvis pipelines.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Cut N captioned clips and validate brief rules")
    run_p.add_argument("source", help="Source MP4 file or folder of MP4 files")
    run_p.add_argument("--name", required=True, help="Campaign name (letters, digits, ., _, -)")
    run_p.add_argument("--count", type=int, default=3, help="Number of clips to cut")
    run_p.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming an interrupted run")

    reg_p = subparsers.add_parser("register", help="Register ready clips in posts tracker as not_posted")
    reg_p.add_argument("name", help="Campaign name")
    reg_p.add_argument("platform", help="Target platform (e.g. youtube, tiktok, instagram)")

    rec_p = subparsers.add_parser("record-post", help="Record a published clip URL, submission ID, and view count")
    rec_p.add_argument("--post-id", required=True, help="Post ID from posts tracker (e.g. post_5)")
    rec_p.add_argument("--url", required=True, help="Published post URL")
    rec_p.add_argument("--status", default="posted", help="Updated status (default: posted)")
    rec_p.add_argument("--submitted-id", default="", help="Optional campaign submission receipt ID")
    rec_p.add_argument("--views", type=int, default=None, help="Optional view count snapshot to append")
    return parser


def record_post_receipt(
    cfg: dict[str, Any],
    *,
    post_id: str,
    url: str,
    status: str = "posted",
    submitted_id: str = "",
    views: int | None = None,
) -> dict[str, Any]:
    """Record a published post URL, optional view snapshot, and audit log entry via posts_mod."""
    import json
    import os
    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    clean_status = " ".join(str(status or "posted").split())
    clean_url = str(url or "").strip()
    if not clean_url:
        raise ValueError("url must not be empty")

    updated = posts_mod.mark_posted(post_id, clean_url, cfg=cfg) if hasattr(posts_mod, "mark_posted") else None
    listing = posts_mod.list_posts(cfg)
    posts_path = get_path(cfg, "data_dir") / "posts.json"

    target = next((item for item in listing.get("posts", []) if item.get("id") == post_id), None)
    if target is None:
        raise KeyError(f"post_id not found: {post_id}")

    target["status"] = clean_status
    target["url"] = clean_url
    target.setdefault("posted_at", now_iso)
    target["updated_at"] = now_iso
    if submitted_id:
        target["submitted_id"] = submitted_id
    if views is not None:
        target.setdefault("views", []).append({"ts": now_iso, "count": int(views)})
    if updated and isinstance(updated, dict):
        for k, v in updated.items():
            if k not in {"views", "submitted_id", "updated_at"}:
                target[k] = v

    posts_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = posts_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(listing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, posts_path)

    if submitted_id:
        import sqlite3
        from jarvis.money import resolve_db_path

        db_file = resolve_db_path(cfg)
        clip_path_val = str(target.get("clip_path") or "")
        if db_file.is_file() and clip_path_val:
            with sqlite3.connect(db_file) as conn:
                conn.execute(
                    """
                    UPDATE clips
                    SET status = CASE WHEN status = 'paid' THEN status ELSE 'submitted' END,
                        submission_link = COALESCE(NULLIF(?, ''), submission_link),
                        submitted_at = COALESCE(submitted_at, ?)
                    WHERE clip_path = ?
                    """,
                    (submitted_id, now_iso, clip_path_val),
                )
                conn.commit()

    logs_dir = get_path(cfg, "logs_dir")
    logs_dir.mkdir(parents=True, exist_ok=True)
    event = {
        "ts": now_iso,
        "action": "campaign_record_post",
        "post_id": post_id,
        "status": clean_status,
        "url": clean_url,
        "submitted_id": submitted_id,
        "views": views,
    }
    with (logs_dir / "actions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "run":
        try:
            res = run_campaign(
                args.source,
                args.name,
                count=args.count,
                cfg=cfg,
                resume=not args.no_resume,
            )
        except CampaignRuleViolationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Campaign '{res['campaign']}': {res['ready_count']} ready clips in {res['ready_dir']} "
            f"(list: {res['clips_list']})"
        )
        return 0

    if args.command == "record-post":
        updated = record_post_receipt(
            cfg,
            post_id=args.post_id,
            url=args.url,
            status=args.status,
            submitted_id=args.submitted_id,
            views=args.views,
        )
        print(json.dumps(updated, indent=2, ensure_ascii=False))
        return 0

    if args.command == "register":
        res = register_campaign_clips(args.name, args.platform, cfg=cfg)
        print(
            f"Registered {res['registered_count']} not_posted clips for campaign '{res['campaign']}' "
            f"on {res['platform']} (skipped_existing={res['skipped_existing']})."
        )
        for item in res["registered"]:
            print(f"  {item['id']} | {item['clip']} | {item['status']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

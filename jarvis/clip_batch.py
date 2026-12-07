"""Batch processor for inbox MP4 clips (isolated per-clip execution + JSON manifest)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Callable
import uuid

from jarvis.captions import CaptionVerificationError, render_window_captions
from jarvis.clipper import (
    check_ram_headroom,
    choose_highlight_window,
    cut_vertical_highlight,
    probe_video,
    select_sentence_segments,
    transcribe_video,
)
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.money import record_finished_clip
from jarvis.safety import assert_not_stopped, redact_text, sanitize_record


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file's binary contents."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deterministic_clip_name(
    source_stem: str,
    index: int,
    start_s: float,
    end_s: float,
    *,
    source_path: Path | None = None,
    content_hash: str | None = None,
) -> str:
    """Return deterministic <source-stem>_<index>_<shorthash>.mp4 output filename hashed from file content."""
    digest = content_hash
    if digest is None and source_path is not None and source_path.is_file():
        digest = file_sha256(source_path)
    identity = digest if digest else source_stem
    payload = f"{identity}:{index}:{start_s:.2f}:{end_s:.2f}".encode("utf-8")
    shorthash = hashlib.sha256(payload).hexdigest()[:8]
    return f"{source_stem}_{index}_{shorthash}.mp4"


def _move_to_done_no_overwrite(src: Path, done_dir: Path) -> Path:
    """Move src into done_dir atomically without ever overwriting an existing destination file."""
    dest = done_dir / src.name
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing done archive file: {dest}")
    try:
        os.link(src, dest)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite existing done archive file: {dest}") from exc
    except OSError:
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            with os.fdopen(fd, "wb") as dst_fh, open(src, "rb") as src_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=65536)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    src.unlink()
    return dest


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    text = json.dumps(sanitize_record(data, preserve_home=True), indent=2, ensure_ascii=False) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _move_file_atomic(src_file: Path, dst_file: Path) -> None:
    """Move src_file to dst_file atomically, falling back across filesystems cleanly."""
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src_file, dst_file)
    except OSError:
        tmp_dst = dst_file.parent / f".{dst_file.name}.{os.getpid()}.tmp"
        try:
            shutil.copy2(src_file, tmp_dst)
            os.replace(tmp_dst, dst_file)
            src_file.unlink(missing_ok=True)
        except Exception:
            tmp_dst.unlink(missing_ok=True)
            raise


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _cleanup_stale_stage_files(drafts_dir: Path, active_pid: int) -> None:
    if not drafts_dir.is_dir():
        return
    for p in drafts_dir.iterdir():
        if not p.is_file() or not p.name.startswith(".stage."):
            continue
        parts = p.name.split(".", 3)
        if len(parts) >= 3 and parts[2].isdigit():
            owner_pid = int(parts[2])
            if owner_pid != active_pid and not _pid_is_alive(owner_pid):
                p.unlink(missing_ok=True)


def load_clip_batch_state(state_path: Path) -> dict[str, Any] | None:
    if not state_path.is_file():
        return None
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _select_windows_for_clip(
    segments: list[dict[str, Any]],
    duration: float,
    cfg: dict[str, Any],
    logger: logging.Logger,
    *,
    segment_selector: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    if segment_selector is not None:
        return segment_selector(segments, duration, cfg, logger)
    if any(seg.get("words") for seg in segments):
        return select_sentence_segments(segments, duration, cfg, logger)
    selection = choose_highlight_window(segments, duration, cfg, logger)
    return [
        {
            "start": float(selection["start"]),
            "end": float(selection["end"]),
            "words": [
                w
                for seg in segments
                for w in (seg.get("words") or [])
                if float(selection["start"]) - 1e-6 <= float(w.get("start", 0.0))
                and float(w.get("end", 0.0)) <= float(selection["end"]) + 1e-6
            ],
            "text": " ".join(
                seg.get("text", "")
                for seg in segments
                if float(seg.get("end", 0.0)) > float(selection["start"])
                and float(seg.get("start", 0.0)) < float(selection["end"])
            ).strip(),
            "selection_source": selection.get("source"),
            "selection_reason": selection.get("reason"),
            "brain_model": selection.get("model"),
        }
    ]


def run_clip_batch(
    cfg: dict[str, Any] | None = None,
    *,
    inbox_dir: Path | None = None,
    drafts_dir: Path | None = None,
    done_dir: Path | None = None,
    data_dir: Path | None = None,
    logger: logging.Logger | None = None,
    ram_override: dict[str, int] | None = None,
    segment_selector: Callable[..., list[dict[str, Any]]] | None = None,
    caption_renderer: Callable[..., Path | None] | None = None,
    ledger_recorder: Callable[..., Any] | None = None,
    resume: bool = False,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Process every MP4 in clips_inbox with persistent per-window checkpointing for sleep/restart resume."""
    config = cfg or load_config()
    ensure_runtime_dirs(config, include_clips=True)
    log = logger or setup_logger("jarvis.clip_batch", get_path(config, "logs_dir") / "clip_batch.log")
    assert_not_stopped(config, "clip_batch")
    check_ram_headroom(config, meminfo_override=ram_override)

    src_inbox = Path(inbox_dir or get_path(config, "clips_inbox")).expanduser().resolve()
    out_drafts = Path(drafts_dir or get_path(config, "clips_drafts")).expanduser().resolve()
    out_done = Path(done_dir or get_path(config, "clips_done")).expanduser().resolve()
    out_data = Path(data_dir or get_path(config, "data_dir")).expanduser().resolve()

    src_inbox.mkdir(parents=True, exist_ok=True)
    out_drafts.mkdir(parents=True, exist_ok=True)
    out_done.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_stage_files(out_drafts, os.getpid())

    mp4_files = sorted(
        (p for p in src_inbox.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: p.name.lower(),
    )

    state_file = Path(state_path or (out_data / "clip_batch_state.json")).expanduser().resolve()
    saved_state = load_clip_batch_state(state_file) if resume else None
    resuming_active = bool(saved_state and saved_state.get("status") == "running")

    started_at = datetime.now(timezone.utc)
    if resuming_active and saved_state and saved_state.get("started_at"):
        try:
            started_at = datetime.fromisoformat(str(saved_state["started_at"]).replace("Z", "+00:00"))
        except ValueError:
            pass
    start_stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    batch_id = str(saved_state["batch_id"]) if (resuming_active and saved_state and saved_state.get("batch_id")) else f"batch_{start_stamp}_{uuid.uuid4().hex[:6]}"
    manifest_path = out_data / f"clip_batch_manifest_{start_stamp}.json"
    latest_path = out_data / "clip_batch_manifest_latest.json"
    checkpoint_root = out_data / "clip_batch_checkpoints" / batch_id

    saved_by_key: dict[str, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []
    state_entries: list[dict[str, Any]] = []
    outputs_total = 0
    errors_total = 0
    low_conf_total = 0
    moved_total = 0

    if resuming_active and saved_state:
        inbox_names = {p.name for p in mp4_files}
        for s_entry in saved_state.get("entries") or []:
            if not isinstance(s_entry, dict):
                continue
            s_name = str(s_entry.get("source_name") or Path(str(s_entry.get("source") or "")).name)
            s_sha = str(s_entry.get("source_sha256") or "")
            if s_sha:
                saved_by_key[f"{s_sha}:{s_name}"] = s_entry
            if s_name:
                saved_by_key[s_name] = s_entry
            # Preserve prior finished entries whose files were already moved to done_dir.
            if s_name and s_name not in inbox_names and s_entry.get("status") in ("completed", "skipped", "failed", "no_segments", "error"):
                state_entries.append(dict(s_entry))
                m_entry = dict(s_entry.get("manifest_entry") or {
                    "source": s_entry.get("source"),
                    "duration": s_entry.get("duration"),
                    "language": s_entry.get("language"),
                    "probability": s_entry.get("probability"),
                    "gate": s_entry.get("gate") or s_entry.get("status"),
                    "segments_produced": int(s_entry.get("segments_produced") or 0),
                    "output_paths": list(s_entry.get("output_paths") or []),
                    "error": s_entry.get("error"),
                })
                entries.append(m_entry)
                outputs_total += int(m_entry.get("segments_produced") or 0)
                if m_entry.get("gate") in ("failed", "error"):
                    errors_total += 1
                elif m_entry.get("gate") in ("low_confidence", "language_mismatch", "skipped"):
                    low_conf_total += 1
                if m_entry.get("moved_to"):
                    moved_total += 1

    def _flush_state(status: str, finished_at: datetime | None = None) -> None:
        state_payload = {
            "batch_id": batch_id,
            "status": status,
            "worker_pid": os.getpid() if status == "running" else None,
            "inbox_dir": str(src_inbox),
            "drafts_dir": str(out_drafts),
            "done_dir": str(out_done),
            "started_at": started_at.isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": finished_at.isoformat() if finished_at else None,
            "entries": state_entries,
        }
        _atomic_write_json(state_file, state_payload)

    def _flush_manifest(status: str, finished_at: datetime | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "batch_id": batch_id,
            "status": status,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat() if finished_at else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "inbox_dir": str(src_inbox),
            "drafts_dir": str(out_drafts),
            "done_dir": str(out_done),
            "clips_seen": len(mp4_files) + sum(1 for e in state_entries if str(e.get("source_name") or "") not in {p.name for p in mp4_files}),
            "clips_attempted": len(entries),
            "outputs_produced": outputs_total,
            "low_confidence_skipped": low_conf_total,
            "errors": errors_total,
            "moved_to_done": moved_total,
            "entries": entries,
        }
        _atomic_write_json(manifest_path, payload)
        _atomic_write_json(latest_path, payload)
        _flush_state(status, finished_at=finished_at)
        payload["manifest_path"] = str(manifest_path)
        payload["latest_manifest_path"] = str(latest_path)
        payload["state_path"] = str(state_file)
        return payload

    for src in mp4_files:
        assert_not_stopped(config, f"clip_batch:{src.name}")
        src_digest = file_sha256(src) if src.is_file() else ""
        prior_entry = saved_by_key.get(f"{src_digest}:{src.name}") or saved_by_key.get(src.name)

        if resuming_active and prior_entry and prior_entry.get("status") in ("completed", "skipped", "failed", "no_segments"):
            m_entry = dict(prior_entry.get("manifest_entry") or {
                "source": str(src),
                "duration": prior_entry.get("duration"),
                "language": prior_entry.get("language"),
                "probability": prior_entry.get("probability"),
                "gate": prior_entry.get("gate") or prior_entry.get("status"),
                "segments_produced": int(prior_entry.get("segments_produced") or 0),
                "output_paths": list(prior_entry.get("output_paths") or []),
                "error": prior_entry.get("error"),
            })
            if prior_entry.get("status") == "completed" and src.exists() and not (out_done / src.name).exists():
                dest = _move_to_done_no_overwrite(src, out_done)
                m_entry["moved_to"] = str(dest)
            entries.append(m_entry)
            state_entries.append(dict(prior_entry))
            outputs_total += int(m_entry.get("segments_produced") or 0)
            if m_entry.get("gate") in ("failed", "error"):
                errors_total += 1
            elif m_entry.get("gate") in ("low_confidence", "language_mismatch", "skipped"):
                low_conf_total += 1
            if m_entry.get("moved_to"):
                moved_total += 1
            _flush_manifest("running")
            continue

        entry: dict[str, Any] = {
            "source": str(src),
            "duration": None,
            "language": None,
            "probability": None,
            "gate": "in_progress",
            "segments_produced": 0,
            "output_paths": [],
            "error": None,
        }
        state_entry: dict[str, Any] = dict(prior_entry) if (resuming_active and prior_entry and prior_entry.get("status") == "in_progress") else {
            "source": str(src),
            "source_name": src.name,
            "source_sha256": src_digest,
            "status": "in_progress",
            "completed_windows": {},
        }
        state_entry["source"] = str(src)
        state_entry["source_name"] = src.name
        state_entry["source_sha256"] = src_digest
        state_entry["status"] = "in_progress"
        state_entry.setdefault("completed_windows", {})

        entries.append(entry)
        state_entries.append(state_entry)
        _flush_manifest("running")
        try:
            vinfo = probe_video(src)
            entry["duration"] = round(vinfo.duration, 2)
            state_entry["duration"] = entry["duration"]

            if (
                resuming_active
                and isinstance(state_entry.get("segments"), list)
                and state_entry.get("segments")
                and state_entry.get("whisper_model")
            ):
                segments = list(state_entry["segments"])
                used_model = str(state_entry["whisper_model"])
                meta: dict[str, Any] = {
                    "detected_language": state_entry.get("language"),
                    "language_probability": state_entry.get("probability"),
                    "gate": "passed",
                }
            else:
                meta = {}
                segments, used_model = transcribe_video(src, config, log, has_audio=vinfo.has_audio, meta_out=meta)
                state_entry["segments"] = segments
                state_entry["whisper_model"] = used_model
                state_entry["language"] = meta.get("detected_language")
                state_entry["probability"] = meta.get("language_probability")

            entry["language"] = meta.get("detected_language")
            entry["probability"] = meta.get("language_probability")
            entry["whisper_model"] = used_model

            if meta.get("skipped") or meta.get("gate") in ("low_confidence", "language_mismatch", "skipped"):
                gate_name = str(meta.get("gate") or "skipped")
                skip_reason = redact_text(str(meta.get("skip_reason") or f"Clip skipped by gate '{gate_name}'"), preserve_home=True)
                entry["gate"] = gate_name
                entry["reason"] = skip_reason
                state_entry["status"] = "skipped"
                state_entry["gate"] = gate_name
                low_conf_total += 1
            else:
                total_words = sum(len(seg.get("words") or []) for seg in segments)
                if meta.get("failed") or used_model is None or not segments or total_words == 0:
                    fail_reason = redact_text(
                        str(
                            meta.get("error")
                            or ("Transcription produced zero words" if used_model else "faster-whisper unavailable or model load failed")
                        ),
                        preserve_home=True,
                    )
                    log.error("Clip transcription rejected for %s: %s", src.name, fail_reason)
                    entry["gate"] = "failed"
                    entry["error"] = fail_reason
                    state_entry["status"] = "failed"
                    state_entry["gate"] = "failed"
                    state_entry["error"] = fail_reason
                    errors_total += 1
                else:
                    entry["gate"] = "passed"
                    if resuming_active and isinstance(state_entry.get("windows"), list) and state_entry["windows"]:
                        windows = list(state_entry["windows"])
                    else:
                        windows = _select_windows_for_clip(
                            segments,
                            vinfo.duration,
                            config,
                            log,
                            segment_selector=segment_selector,
                        )
                        state_entry["windows"] = windows
                    _flush_state("running")

                    if not windows:
                        entry["gate"] = "no_segments"
                        state_entry["status"] = "no_segments"
                        state_entry["gate"] = "no_segments"
                    else:
                        staged_items: list[tuple[Path, Path, Path | None, Path | None, dict[str, Any], dict[str, Any] | None]] = []
                        if (out_done / src.name).exists():
                            raise FileExistsError(
                                f"Refusing to overwrite existing done archive file: {out_done / src.name}"
                            )
                        caption_events = 0
                        renderer = caption_renderer or render_window_captions
                        src_ckpt_dir = checkpoint_root / (src_digest or src.stem)
                        src_ckpt_dir.mkdir(parents=True, exist_ok=True)
                        completed_map = state_entry.setdefault("completed_windows", {})
                        try:
                            for idx, win in enumerate(windows, start=1):
                                start_s = float(win["start"])
                                end_s = float(win["end"])
                                out_name = deterministic_clip_name(
                                    src.stem,
                                    idx,
                                    start_s,
                                    end_s,
                                    content_hash=src_digest,
                                )
                                out_path = out_drafts / out_name
                                saved_win = completed_map.get(str(idx)) if isinstance(completed_map, dict) else None
                                saved_stage = Path(str(saved_win.get("stage_path"))) if (isinstance(saved_win, dict) and saved_win.get("stage_path")) else None
                                if saved_win and saved_stage is not None and saved_stage.is_file():
                                    saved_png = Path(str(saved_win["stage_png"])) if saved_win.get("stage_png") else None
                                    final_png = out_path.with_suffix(".verify.png") if (saved_png and saved_png.is_file()) else None
                                    cap_dict = {
                                        "events": int(saved_win.get("caption_events") or 0),
                                        "frame_check": saved_win.get("frame_check"),
                                    }
                                    caption_events += int(saved_win.get("caption_events") or 0)
                                    staged_items.append((saved_stage, out_path, saved_png if final_png else None, final_png, win, cap_dict))
                                    continue

                                stage_path = src_ckpt_dir / out_name
                                if stage_path.exists():
                                    stage_path.unlink()
                                try:
                                    cut_vertical_highlight(
                                        src,
                                        stage_path,
                                        start_s,
                                        end_s,
                                        vinfo.has_audio,
                                        config,
                                        log,
                                    )
                                    cap_info = renderer(stage_path, win, config, log)
                                except Exception:
                                    stage_path.unlink(missing_ok=True)
                                    stage_path.with_suffix(".verify.png").unlink(missing_ok=True)
                                    raise
                                stage_png: Path | None = None
                                final_png: Path | None = None
                                win_events = 0
                                frame_check_obj = None
                                if isinstance(cap_info, dict):
                                    if cap_info.get("passed") is False:
                                        raise CaptionVerificationError(
                                            str(cap_info.get("failure_reason") or "Caption frame verification failed"),
                                            cap_info,
                                        )
                                    win_events = int(cap_info.get("events", 0))
                                    caption_events += win_events
                                    frame_check_obj = cap_info.get("frame_check") if isinstance(cap_info.get("frame_check"), dict) else None
                                    if cap_info.get("verification_png"):
                                        stage_png = Path(str(cap_info["verification_png"]))
                                        final_png = out_path.with_suffix(".verify.png")
                                completed_map[str(idx)] = {
                                    "out_name": out_name,
                                    "stage_path": str(stage_path),
                                    "stage_png": str(stage_png) if stage_png else None,
                                    "caption_events": win_events,
                                    "frame_check": frame_check_obj,
                                }
                                _flush_state("running")
                                staged_items.append((stage_path, out_path, stage_png, final_png, win, cap_info if isinstance(cap_info, dict) else None))

                            rendered_paths: list[str] = []
                            verification_pngs: list[str] = []
                            frame_checks: list[dict[str, Any]] = []
                            ledger_ids: list[str] = []
                            for stage_path, out_path, stage_png, final_png, win, cap_info in staged_items:
                                _move_file_atomic(stage_path, out_path)
                                if stage_png is not None and stage_png.exists() and final_png is not None:
                                    _move_file_atomic(stage_png, final_png)
                                    verification_pngs.append(str(final_png))
                                if cap_info and isinstance(cap_info.get("frame_check"), dict):
                                    frame_checks.append(cap_info["frame_check"])
                                rendered_paths.append(str(out_path))
                                if ledger_recorder is not None:
                                    rec_row = ledger_recorder(out_path, win, config, log)
                                else:
                                    rec_row = record_finished_clip(
                                        out_path,
                                        campaign_id=None,
                                        cfg=config,
                                        db_path=out_data / "money.db",
                                    )
                                if isinstance(rec_row, dict) and rec_row.get("id"):
                                    ledger_ids.append(str(rec_row["id"]))

                            entry["segments_produced"] = len(rendered_paths)
                            entry["output_paths"] = rendered_paths
                            entry["caption_events"] = caption_events
                            entry["verification_pngs"] = verification_pngs
                            entry["frame_checks"] = frame_checks
                            entry["ledger_clip_ids"] = ledger_ids
                            outputs_total += len(rendered_paths)

                            if rendered_paths:
                                dest = _move_to_done_no_overwrite(src, out_done)
                                entry["moved_to"] = str(dest)
                                moved_total += 1
                            state_entry["status"] = "completed"
                            state_entry["gate"] = "passed"
                            shutil.rmtree(src_ckpt_dir, ignore_errors=True)
                        except Exception:
                            shutil.rmtree(src_ckpt_dir, ignore_errors=True)
                            for stage_path, _out_path, stage_png, _final_png, _win, _cap in staged_items:
                                for leftover in (stage_path, stage_path.with_suffix(".verify.png"), stage_png):
                                    if leftover is not None and leftover.exists():
                                        leftover.unlink(missing_ok=True)
                            raise
        except CaptionVerificationError as exc:
            err_txt = redact_text(str(exc), preserve_home=True)
            log.error("Frame check failed for %s (no draft written): %s", src.name, err_txt)
            entry["gate"] = "failed"
            entry["error"] = err_txt
            state_entry["status"] = "failed"
            state_entry["gate"] = "failed"
            state_entry["error"] = err_txt
            errors_total += 1
        except Exception as exc:
            err_txt = redact_text(str(exc), preserve_home=True)
            log.error("Batch error processing %s (continuing batch): %s", src.name, err_txt)
            entry["gate"] = "error"
            entry["error"] = err_txt
            state_entry["status"] = "error"
            state_entry["gate"] = "error"
            state_entry["error"] = err_txt
            errors_total += 1
        finally:
            state_entry["manifest_entry"] = dict(entry)
            _flush_manifest("running")

    done_payload = _flush_manifest("completed", finished_at=datetime.now(timezone.utc))
    shutil.rmtree(checkpoint_root, ignore_errors=True)
    try:
        from jarvis.resilience import record_last_run

        record_last_run(config, source=f"clip_batch:{batch_id}")
    except Exception:
        pass
    return done_payload


def resume_clip_batch(
    cfg: dict[str, Any] | None = None,
    *,
    inbox_dir: Path | None = None,
    drafts_dir: Path | None = None,
    done_dir: Path | None = None,
    data_dir: Path | None = None,
    state_path: Path | None = None,
    pid_checker: Callable[[int | None], bool] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Resume an incomplete clip batch from clip_batch_state.json idempotently without redoing finished clips."""
    config = cfg or load_config()
    out_data = Path(data_dir or get_path(config, "data_dir")).expanduser().resolve()
    state_file = Path(state_path or (out_data / "clip_batch_state.json")).expanduser().resolve()
    saved = load_clip_batch_state(state_file)
    if not saved or saved.get("status") != "running":
        return {"resumed": False, "reason": "no_unfinished_batch"}

    checker = pid_checker or _pid_is_alive
    worker_pid = saved.get("worker_pid")
    if worker_pid and int(worker_pid) != os.getpid() and checker(int(worker_pid)):
        return {"resumed": False, "reason": f"batch_worker_alive:{worker_pid}"}

    res_inbox = Path(inbox_dir or saved.get("inbox_dir") or get_path(config, "clips_inbox"))
    res_drafts = Path(drafts_dir or saved.get("drafts_dir") or get_path(config, "clips_drafts"))
    res_done = Path(done_dir or saved.get("done_dir") or get_path(config, "clips_done"))
    manifest = run_clip_batch(
        config,
        inbox_dir=res_inbox,
        drafts_dir=res_drafts,
        done_dir=res_done,
        data_dir=out_data,
        resume=True,
        state_path=state_file,
        **kwargs,
    )
    return {"resumed": True, **manifest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process all inbox MP4 clips in one isolated batch.")
    parser.add_argument("--inbox", type=Path, help="Override clips inbox directory")
    parser.add_argument("--drafts", type=Path, help="Override clips drafts output directory")
    parser.add_argument("--done", type=Path, help="Override clips done archive directory")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted batch without redoing finished clips")
    args = parser.parse_args(argv)

    if args.resume:
        result = resume_clip_batch(inbox_dir=args.inbox, drafts_dir=args.drafts, done_dir=args.done)
    else:
        result = run_clip_batch(inbox_dir=args.inbox, drafts_dir=args.drafts, done_dir=args.done)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    _apply_clip_memory_cap,
    choose_highlight_window,
    cut_vertical_highlight,
    probe_video,
    select_sentence_segments,
    transcribe_video,
)
from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.money import record_finished_clip
from jarvis.safety import assert_not_stopped, redact_text, require_ram_headroom, sanitize_record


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
) -> dict[str, Any]:
    """Process every MP4 in clips_inbox in one isolated run and write a manifest JSON under data/."""
    config = cfg or load_config()
    ensure_runtime_dirs(config, include_clips=True)
    log = logger or setup_logger("jarvis.clip_batch", get_path(config, "logs_dir") / "clip_batch.log")
    assert_not_stopped(config, "clip_batch")
    require_ram_headroom(config, job_name="clip_batch", meminfo_override=ram_override)
    _apply_clip_memory_cap(config, logger=log)

    src_inbox = Path(inbox_dir or get_path(config, "clips_inbox")).expanduser().resolve()
    out_drafts = Path(drafts_dir or get_path(config, "clips_drafts")).expanduser().resolve()
    out_done = Path(done_dir or get_path(config, "clips_done")).expanduser().resolve()
    out_data = Path(data_dir or get_path(config, "data_dir")).expanduser().resolve()

    src_inbox.mkdir(parents=True, exist_ok=True)
    out_drafts.mkdir(parents=True, exist_ok=True)
    out_done.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    mp4_files = sorted(
        (p for p in src_inbox.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: p.name.lower(),
    )

    started_at = datetime.now(timezone.utc)
    start_stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    batch_id = f"batch_{start_stamp}_{uuid.uuid4().hex[:6]}"
    manifest_path = out_data / f"clip_batch_manifest_{start_stamp}.json"
    latest_path = out_data / "clip_batch_manifest_latest.json"

    entries: list[dict[str, Any]] = []
    outputs_total = 0
    errors_total = 0
    low_conf_total = 0
    moved_total = 0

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
            "clips_seen": len(mp4_files),
            "clips_attempted": len(entries),
            "outputs_produced": outputs_total,
            "low_confidence_skipped": low_conf_total,
            "errors": errors_total,
            "moved_to_done": moved_total,
            "entries": entries,
        }
        _atomic_write_json(manifest_path, payload)
        _atomic_write_json(latest_path, payload)
        payload["manifest_path"] = str(manifest_path)
        payload["latest_manifest_path"] = str(latest_path)
        return payload

    for src in mp4_files:
        assert_not_stopped(config, f"clip_batch:{src.name}")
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
        entries.append(entry)
        _flush_manifest("running")
        try:
            vinfo = probe_video(src)
            entry["duration"] = round(vinfo.duration, 2)

            meta: dict[str, Any] = {}
            segments, used_model = transcribe_video(src, config, log, has_audio=vinfo.has_audio, meta_out=meta)
            entry["language"] = meta.get("detected_language")
            entry["probability"] = meta.get("language_probability")
            entry["whisper_model"] = used_model

            if meta.get("skipped") or meta.get("gate") in ("low_confidence", "language_mismatch", "skipped"):
                gate_name = str(meta.get("gate") or "skipped")
                skip_reason = redact_text(str(meta.get("skip_reason") or f"Clip skipped by gate '{gate_name}'"), preserve_home=True)
                entry["gate"] = gate_name
                entry["reason"] = skip_reason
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
                    errors_total += 1
                else:
                    entry["gate"] = "passed"
                    windows = _select_windows_for_clip(
                        segments,
                        vinfo.duration,
                        config,
                        log,
                        segment_selector=segment_selector,
                    )
                    if not windows:
                        entry["gate"] = "no_segments"
                    else:
                        staged_items: list[tuple[Path, Path, Path | None, Path | None, dict[str, Any], dict[str, Any] | None]] = []
                        if (out_done / src.name).exists():
                            raise FileExistsError(
                                f"Refusing to overwrite existing done archive file: {out_done / src.name}"
                            )
                        src_digest = file_sha256(src)
                        caption_events = 0
                        renderer = caption_renderer or render_window_captions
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
                                stage_path = out_drafts / f".stage.{os.getpid()}.{out_name}"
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
                                if isinstance(cap_info, dict):
                                    if cap_info.get("passed") is False:
                                        raise CaptionVerificationError(
                                            str(cap_info.get("failure_reason") or "Caption frame verification failed"),
                                            cap_info,
                                        )
                                    caption_events += int(cap_info.get("events", 0))
                                    if cap_info.get("verification_png"):
                                        stage_png = Path(str(cap_info["verification_png"]))
                                        final_png = out_path.with_suffix(".verify.png")
                                staged_items.append((stage_path, out_path, stage_png, final_png, win, cap_info if isinstance(cap_info, dict) else None))

                            rendered_paths: list[str] = []
                            verification_pngs: list[str] = []
                            frame_checks: list[dict[str, Any]] = []
                            ledger_ids: list[str] = []
                            for stage_path, out_path, stage_png, final_png, win, cap_info in staged_items:
                                os.replace(stage_path, out_path)
                                if stage_png is not None and stage_png.exists() and final_png is not None:
                                    os.replace(stage_png, final_png)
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
                        except Exception:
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
            errors_total += 1
        except Exception as exc:
            err_txt = redact_text(str(exc), preserve_home=True)
            log.error("Batch error processing %s (continuing batch): %s", src.name, err_txt)
            entry["gate"] = "error"
            entry["error"] = err_txt
            errors_total += 1
        finally:
            _flush_manifest("running")

    return _flush_manifest("completed", finished_at=datetime.now(timezone.utc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process all inbox MP4 clips in one isolated batch.")
    parser.add_argument("--inbox", type=Path, help="Override clips inbox directory")
    parser.add_argument("--drafts", type=Path, help="Override clips drafts output directory")
    parser.add_argument("--done", type=Path, help="Override clips done archive directory")
    args = parser.parse_args(argv)

    result = run_clip_batch(inbox_dir=args.inbox, drafts_dir=args.drafts, done_dir=args.done)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

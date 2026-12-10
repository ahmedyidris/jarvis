"""Regression tests for RAG embedded count and ChromeOS mount filtering."""

from __future__ import annotations

from pathlib import Path as RealPath
from unittest.mock import patch

from jarvis.diagnostics import _collect_disk_mounts, format_scan_summary, scan_system


def test_diagnostics_preserves_embedded_chunks_count() -> None:
    fake_rag = {
        "chunks_total": 158,
        "embedded_chunks": 158,
        "mode": "hybrid",
        "ollama_status": "ok",
    }
    with patch("jarvis.diagnostics.get_rag_status", return_value=fake_rag):
        report = scan_system(cfg={}, include_processes=False)
    rag_section = report["jarvis"]["rag"]
    assert rag_section["embedded_chunks"] == 158
    rendered = format_scan_summary(report)
    assert "RAG=158/158 (hybrid)" in rendered


def test_collect_disk_mounts_skips_readonly_cros_mounts(tmp_path) -> None:
    mounts_content = (
        "cros-root / ext4 rw,relatime 0 0\n"
        "hostfs /opt/google/cros-containers fuse.cros-hostfs ro,nosuid,nodev 0 0\n"
        "fonts /mnt/chromeos/fonts 9p ro,nosuid,nodev 0 0\n"
    )

    orig_is_file = RealPath.is_file
    orig_read_text = RealPath.read_text

    def fake_is_file(self):
        if str(self) == "/proc/mounts":
            return True
        return orig_is_file(self)

    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/proc/mounts":
            return mounts_content
        return orig_read_text(self, *args, **kwargs)

    with patch.object(RealPath, "is_file", fake_is_file), patch.object(RealPath, "read_text", fake_read_text):
        disks = _collect_disk_mounts({"paths": {"jarvis_home": str(tmp_path)}})

    mounts = [d["mount"] for d in disks]
    assert "/opt/google/cros-containers" not in mounts
    assert "/mnt/chromeos/fonts" not in mounts

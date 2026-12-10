"""Regression test: exported diagnostic bundle strips active home path."""

from __future__ import annotations

import zipfile
from unittest.mock import patch

from jarvis.diagnostics import export_diagnostic_bundle
from jarvis.safety import get_user_home


def test_export_diagnostic_bundle_strips_home_paths(tmp_path) -> None:
    cfg = {
        "paths": {
            "jarvis_home": str(tmp_path),
            "data_dir": str(tmp_path / "data"),
            "bundles_dir": str(tmp_path / "data" / "bundles"),
        }
    }
    home_str = str(get_user_home())
    with (
        patch("jarvis.diagnostics.scan_system", return_value={"root": f"{home_str}/jarvis"}),
        patch("jarvis.diagnostics.scan_cleanable_targets", return_value={"targets": [f"{home_str}/jarvis/logs"]}),
        patch("jarvis.security_audit.run_security_audit", return_value={"status": "pass", "home": home_str}),
        patch("jarvis.model_router.select_model", return_value={"provider": "gemini", "home": home_str}),
    ):
        res = export_diagnostic_bundle(output_path=tmp_path / "out.zip", include_clean_dry_run=True, cfg=cfg)

    with zipfile.ZipFile(res["bundle_path"]) as zf:
        for name in zf.namelist():
            content = zf.read(name).decode("utf-8")
            assert home_str not in content, f"{home_str} leaked into {name}"

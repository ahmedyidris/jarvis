"""Offline unit tests for PEP 621 packaging, console entrypoints, and cross-platform fallbacks."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
from unittest import mock

import jarvis
from jarvis import cli as jarvis_cli, config as jarvis_config, safety, security_audit


def _parse_semver(ver: str) -> tuple[int, ...]:
    nums = []
    for part in str(ver).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
    return tuple(nums)


class PackagingTests(unittest.TestCase):
    def test_pyproject_toml_metadata_extras_and_version(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        pyproject_path = repo_root / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file(), f"Missing {pyproject_path}")

        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(data["build-system"]["build-backend"], "setuptools.build_meta")

        proj = data["project"]
        self.assertEqual(proj["name"], "jarvis-assistant")
        self.assertEqual(proj["requires-python"], ">=3.10")
        self.assertEqual(proj["dependencies"], [])
        self.assertGreaterEqual(_parse_semver(proj["version"]), (1, 0, 0))
        self.assertEqual(proj["version"], jarvis.__version__)

        extras = proj["optional-dependencies"]
        self.assertIn("voice", extras)
        self.assertIn("dev", extras)
        self.assertTrue(any("pytest" in pkg for pkg in extras["dev"]))

        scripts = proj["scripts"]
        for expected_name, expected_target in (
            ("jarvis", "jarvis.cli:main"),
            ("jarvis-diag", "jarvis.diagnostics:main"),
            ("jarvis-enroll", "jarvis.enroll:main"),
            ("jarvis-heartbeat", "jarvis.heartbeat:main"),
            ("jarvis-propose", "jarvis.self_improve:main"),
            ("jarvis-sec-audit", "jarvis.security_audit:main"),
            ("jarvis-status", "jarvis.project_status:main"),
            ("jarvis-dashboard", "jarvis.web_dashboard:main"),
            ("jarvis-worker", "jarvis.lease_worker:main"),
        ):
            self.assertEqual(scripts.get(expected_name), expected_target)

    def test_all_console_scripts_resolve_and_handle_help_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = data["project"]["scripts"]

        for script_name, target in scripts.items():
            with self.subTest(script=script_name, target=target):
                fn = jarvis_cli.resolve_entrypoint(target)
                self.assertTrue(callable(fn))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    with self.assertRaises(SystemExit) as ctx:
                        fn(["--help"])
                self.assertEqual(ctx.exception.code, 0)
                self.assertIn("usage:", buf.getvalue().lower())

    def test_unified_cli_dispatch_and_cross_platform_guards(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = jarvis_cli.main(["version"])
        self.assertEqual(rc, 0)
        self.assertIn(jarvis.__version__, buf.getvalue())

        # Unified CLI forwards args to diagnostics entrypoint cleanly
        diag_out = io.StringIO()
        with contextlib.redirect_stdout(diag_out):
            rc_diag = jarvis_cli.main(["diag", "scan", "--no-procs", "--json"])
        self.assertEqual(rc_diag, 0)
        parsed = json.loads(diag_out.getvalue())
        self.assertTrue(parsed["ok"])

        # Windows / missing `resource` module guard returns cleanly without crashing
        with mock.patch.object(safety, "resource", None):
            cap_res = safety.apply_process_memory_cap(max_mb=1536, cfg={"paths": {"jarvis_home": "."}})
        self.assertFalse(cap_res["applied"])
        self.assertEqual(cap_res["reason"], "resource_unavailable")

        # Wheel-install fallback when no default config.json exists in cwd or package parent
        tmp_dir = Path(tempfile.mkdtemp(prefix="jarvis_pkg_cfg_"))
        try:
            with (
                mock.patch.object(jarvis_config, "DEFAULT_CONFIG_PATH", tmp_dir / "missing.json"),
                mock.patch("pathlib.Path.cwd", return_value=tmp_dir),
                mock.patch("pathlib.Path.home", return_value=tmp_dir),
                mock.patch.dict("os.environ", {"JARVIS_CONFIG": ""}, clear=False),
            ):
                loaded = jarvis_config.load_config()
            self.assertEqual(loaded["_resolved_paths"]["jarvis_home"], tmp_dir.resolve())
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_release_workflow_present_builds_sdist_wheel_without_secrets(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        rel_yml = repo_root / ".github" / "workflows" / "release.yml"
        self.assertTrue(rel_yml.is_file(), f"Missing {rel_yml}")

        rel_txt = rel_yml.read_text(encoding="utf-8")
        self.assertIn("tags:", rel_txt)
        self.assertIn("v*", rel_txt)
        self.assertIn("python -m build", rel_txt)
        self.assertIn("twine check", rel_txt)
        self.assertNotIn("secrets.", rel_txt)

        for line_no, line in enumerate(rel_txt.splitlines(), 1):
            for rule_name, pat in security_audit._TRACKED_SECRET_RULES:
                self.assertIsNone(
                    pat.search(line),
                    f"Unexpected secret pattern {rule_name} in release.yml:{line_no}",
                )


if __name__ == "__main__":
    unittest.main()

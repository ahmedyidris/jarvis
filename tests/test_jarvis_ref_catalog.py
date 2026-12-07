"""Offline stdlib-only unit tests for docs/reference notes and jarvis.ref_catalog."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from jarvis import ref_catalog


class RefCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.ref_dir = self.repo_root / "docs" / "reference"
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_ref_catalog_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reference_docs_exist_non_empty_and_cover_core_topics(self) -> None:
        expected = {
            "local_qwen4_uncensored": (
                "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
                "qwen4exp",
                "Apache-2.0",
                "138 MB LoRA",
                "32 GB unified memory",
            ),
            "gold_nowcast_model": (
                "80+",
                "15-minute",
                "walk-forward",
                "60-minute",
                "uncertainty bands",
            ),
            "networking_roadmap": (
                "Cisco Packet Tracer",
                "GNS3",
                "Wireshark",
                "WinBox",
                "CCNA",
                "MTCNA",
                "CCNP Enterprise",
                "MTCRE",
                "IT Support Technician",
                "Network Support Technician",
                "Wireless Network Technician",
                "telecoms, ISPs, banks",
            ),
            "gguf_model_archive": (
                "mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF",
                "3,464,056,224",
                "d7804d26f81d6a5604a16bbc0acf902f5a1b1c4ac8bf7acf1452a58965746ce4",
                "mradermacher/Qwen3.5-9B-heretic-v2-GGUF",
                "5,629,109,696",
                "92c996eaa58f14d0fa01a2558369c29d0388d2d1ed7f84150148ff5227afe59c",
                "15 GiB",
                "huggingface-cli",
                "Assistant_Pepe_70B",
                "mmproj",
            ),
        }

        docs = ref_catalog.list_reference_docs()
        by_id = {d["id"]: d for d in docs}
        for doc_id, markers in expected.items():
            md_path = self.ref_dir / f"{doc_id}.md"
            self.assertTrue(md_path.is_file(), f"Missing {md_path}")
            self.assertGreater(md_path.stat().st_size, 200, f"Empty/tiny reference doc: {md_path}")
            self.assertIn(doc_id, by_id)
            loaded = ref_catalog.load_reference_doc(doc_id)
            self.assertEqual(loaded["id"], doc_id)
            self.assertGreater(loaded["line_count"], 10)
            self.assertTrue(loaded["headings"])
            for marker in markers:
                self.assertIn(marker, loaded["content"])

    def test_search_load_traversal_guard_and_cli_json(self) -> None:
        qwen_hits = ref_catalog.search_reference_docs("qwen4exp 138 MB LoRA Q4_K_M")
        self.assertTrue(qwen_hits)
        self.assertEqual(qwen_hits[0]["id"], "local_qwen4_uncensored")
        self.assertGreaterEqual(len(qwen_hits[0]["snippets"]), 1)

        gold_hits = ref_catalog.search_reference_docs("walk-forward gold nowcasting uncertainty bands")
        self.assertTrue(gold_hits)
        self.assertEqual(gold_hits[0]["id"], "gold_nowcast_model")

        net_hits = ref_catalog.search_reference_docs("Wireshark MTCNA VLANs")
        self.assertTrue(net_hits)
        self.assertEqual(net_hits[0]["id"], "networking_roadmap")

        archive_hits = ref_catalog.search_reference_docs("SOMPOA heretic sha256sum Q6_K")
        self.assertTrue(archive_hits)
        self.assertEqual(archive_hits[0]["id"], "gguf_model_archive")

        self.assertEqual(ref_catalog.search_reference_docs("   "), [])

        for bad_id in ("../README.md", "../../config.json", "sub/doc", ".hidden", ""):
            with self.assertRaises(ValueError):
                ref_catalog.load_reference_doc(bad_id)

        with self.assertRaises(FileNotFoundError):
            ref_catalog.load_reference_doc("nonexistent_reference_note")

        out_list = io.StringIO()
        with contextlib.redirect_stdout(out_list):
            rc = ref_catalog.main(["--json", "list"])
        self.assertEqual(rc, 0)
        parsed_list = json.loads(out_list.getvalue())
        self.assertEqual(len(parsed_list), 4)

        out_search = io.StringIO()
        with contextlib.redirect_stdout(out_search):
            rc_s = ref_catalog.main(["--json", "search", "WinBox", "MTCRE"])
        self.assertEqual(rc_s, 0)
        parsed_search = json.loads(out_search.getvalue())
        self.assertEqual(parsed_search[0]["id"], "networking_roadmap")

        out_err = io.StringIO()
        with contextlib.redirect_stdout(out_err):
            rc_err = ref_catalog.main(["--json", "show", "../escape"])
        self.assertEqual(rc_err, 1)
        self.assertFalse(json.loads(out_err.getvalue())["ok"])

    def test_portable_resolution_across_env_root_cfg_and_packaged_cwd_fallback(self) -> None:
        ws_root = self.tmp / "portable_ws"
        custom_ref = ws_root / "docs" / "reference"
        custom_ref.mkdir(parents=True, exist_ok=True)
        (custom_ref / "custom_note.md").write_text(
            "# Custom Windows/macOS Note\n\nPortable DNS and VLAN reference.\n",
            encoding="utf-8",
        )

        # 1) JARVIS_ROOT override resolves portably regardless of cwd
        with mock.patch.dict(os.environ, {"JARVIS_HOME": "", "JARVIS_ROOT": str(ws_root)}, clear=False):
            resolved_env = ref_catalog.resolve_reference_dir()
            self.assertEqual(resolved_env, custom_ref.resolve(strict=False))
            docs = ref_catalog.list_reference_docs()
            self.assertEqual([d["id"] for d in docs], ["custom_note"])

        # 2) JARVIS_HOME override wins cleanly
        with mock.patch.dict(os.environ, {"JARVIS_HOME": str(ws_root), "JARVIS_ROOT": ""}, clear=False):
            self.assertEqual(ref_catalog.resolve_reference_dir(), custom_ref.resolve(strict=False))

        # 3) Explicit cfg dict overrides cleanly
        cfg = {"paths": {"jarvis_home": str(ws_root)}}
        self.assertEqual(ref_catalog.resolve_reference_dir(cfg=cfg), custom_ref.resolve(strict=False))

        # 4) Packaged/installed fallback when DEFAULT_HOME lacks docs/reference -> falls back to Path.cwd()
        site_pkg_dummy = self.tmp / "site_packages_root"
        pkg_dummy = site_pkg_dummy / "jarvis"
        pkg_dummy.mkdir(parents=True, exist_ok=True)
        with (
            mock.patch.dict(os.environ, {"JARVIS_HOME": "", "JARVIS_ROOT": ""}, clear=False),
            mock.patch.object(ref_catalog, "DEFAULT_HOME", site_pkg_dummy),
            mock.patch.object(ref_catalog, "PACKAGE_DIR", pkg_dummy),
            mock.patch("pathlib.Path.cwd", return_value=ws_root),
        ):
            self.assertEqual(ref_catalog.resolve_reference_dir(), custom_ref.resolve(strict=False))
            hits = ref_catalog.search_reference_docs("Portable VLAN")
            self.assertEqual([h["id"] for h in hits], ["custom_note"])


if __name__ == "__main__":
    unittest.main()

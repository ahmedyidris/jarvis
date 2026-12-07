"""Offline unit tests for Stage 3 Hybrid SQLite RAG index, Ollama embeddings, RRF fusion, and fallback."""
from __future__ import annotations

import copy
import io
import json
import logging
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis.core import JarvisCore
from jarvis.config import load_config, setup_logger
from jarvis.memory import MemoryStore
from jarvis.rag import RagIndex, chunk_markdown, rrf_fuse
from jarvis.safety import append_action


def _temp_cfg(base_dir: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["jarvis_home"] = str(base_dir)
    cfg["_resolved_paths"] = {
        "jarvis_home": base_dir,
        "clips_root": base_dir / "clips_root",
        "clips_inbox": base_dir / "inbox",
        "clips_drafts": base_dir / "drafts",
        "logs_dir": base_dir / "logs",
        "data_dir": base_dir / "data",
        "approvals_pending_dir": base_dir / "approvals" / "pending",
        "approvals_approved_dir": base_dir / "approvals" / "approved",
        "memory_dir": base_dir / "data" / "memory",
        "stop_file": base_dir / "STOP",
        "env_file": base_dir / "config" / ".env",
    }
    return cfg


class _FakeHttpResp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class HybridRagTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_rag_test_"))
        self.cfg = _temp_cfg(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chunking_preserves_heading_paths_metadata_and_sources(self) -> None:
        wiki_md = (
            "---\n"
            "title: Payout Ops Playbook\n"
            "category: Concepts\n"
            "tags: [cenoa, payout]\n"
            "last_updated: 2026-12-06\n"
            "---\n\n"
            "# Payout Ops Playbook\n\n"
            "## USD Routing\n\n"
            "Route Outlier USD payouts via Cenoa or Elevate Pay.\n"
            "```bash\n# comment inside code fence must not become heading\necho gsk_secret_token_999\n```\n\n"
            "### Settlement Fees\n\n"
            "Keep wire fees under 1%.\n"
        )
        wiki_chunks = chunk_markdown(
            wiki_md,
            source_type="wiki",
            source_path=self.tmp / "data" / "memory" / "wiki" / "payout-ops-playbook.md",
            slug="payout-ops-playbook",
        )
        paths = [c["heading_path"] for c in wiki_chunks]
        self.assertTrue(any("Payout Ops Playbook > USD Routing" in p for p in paths), paths)
        self.assertTrue(any("USD Routing > Settlement Fees" in p for p in paths), paths)
        self.assertFalse(any("comment inside code fence" in p for p in paths), paths)
        joined = "\n".join(c["content"] for c in wiki_chunks)
        self.assertNotIn("gsk_secret_token_999", joined)
        self.assertTrue(all(c["metadata"]["slug"] == "payout-ops-playbook" for c in wiki_chunks))

        # Populate DECISIONS.md, facts.jsonl (via MemoryStore), and actions.jsonl
        (self.tmp / "DECISIONS.md").write_text(
            "# Decisions\n\n## Architecture\n\n"
            "1. **Circuit Breaker Cap**: Enforce daily quota caps before calling Gemini.\n\n"
            "2. **Local Embeddings**: Prefer nomic-embed-text on localhost Ollama.\n",
            encoding="utf-8",
        )
        store = MemoryStore(self.cfg)
        store.remember(
            title="Egypt Payout Channels",
            content="Cenoa gives virtual USD banking with low FX spread.",
            tags=["cenoa", "egypt"],
            category="Learnings",
        )
        append_action(
            action="clip_export",
            risk_level="safe_local",
            status="ok",
            detail={"campaign": "whop_gaming", "clips": 3},
            cfg=self.cfg,
        )

        idx = RagIndex(self.cfg)
        res = idx.index(embed=False)
        self.assertTrue((self.tmp / "data" / "rag.sqlite").is_file())
        self.assertGreaterEqual(res["chunks_total"], 4)
        self.assertEqual(res["mode"], "fts5_only")

        dec_hits = idx.search("Circuit Breaker Cap", source_types=("decisions",))
        self.assertEqual(len(dec_hits), 1)
        self.assertIn("Architecture > 1. Circuit Breaker Cap", dec_hits[0]["heading_path"])

        fact_hits = idx.search("Egypt Payout Channels", source_types=("facts",))
        self.assertGreaterEqual(len(fact_hits), 1)
        self.assertEqual(fact_hits[0]["source_type"], "facts")

        action_hits = idx.search("whop_gaming", source_types=("actions",))
        self.assertGreaterEqual(len(action_hits), 1)
        self.assertEqual(action_hits[0]["source_type"], "actions")

    def test_rrf_fusion_and_hybrid_ollama_embeddings(self) -> None:
        # Pure RRF math: item ranked #2 in both lists beats items appearing only #1 in one list
        fts = [{"chunk_id": "only_fts", "content": "a"}, {"chunk_id": "both", "content": "b"}]
        sem = [{"chunk_id": "only_sem", "semantic_score": 0.99, "content": "c"}, {"chunk_id": "both", "semantic_score": 0.85, "content": "b"}]
        fused = rrf_fuse(fts, sem, k=60, limit=3)
        self.assertEqual(fused[0]["chunk_id"], "both")
        self.assertEqual(fused[0]["fts_rank"], 2)
        self.assertEqual(fused[0]["semantic_rank"], 2)
        self.assertGreater(fused[0]["rrf_score"], fused[1]["rrf_score"])

        # Real index + mocked Ollama /api/embeddings endpoint returning deterministic 3D vectors
        MemoryStore(self.cfg).remember(
            title="Banking Wire Rails",
            content="Settlement uses IBAN swiftcorridor clearing with zero middleman deductions.",
            tags=["iban", "swiftcorridor"],
            category="Learnings",
        )
        (self.tmp / "DECISIONS.md").write_text(
            "## Clips\n\n1. **Subtitles**: Burn bottom-safe Arabic ASS subtitles.\n",
            encoding="utf-8",
        )

        def _fake_vec(text: str) -> list[float]:
            low = text.lower()
            if "swiftcorridor" in low or "iban" in low or "remittance" in low:
                return [0.98, 0.02, 0.0]
            if "subtitle" in low or "ass" in low or "arabic" in low:
                return [0.02, 0.98, 0.0]
            return [0.0, 0.0, 1.0]

        ollama_calls: list[str] = []

        def fake_urlopen(req, timeout=3.0):
            ollama_calls.append(req.full_url)
            payload = json.loads(req.data.decode("utf-8"))
            txt = payload.get("prompt") or payload.get("input") or ""
            return _FakeHttpResp({"embedding": _fake_vec(txt)})

        idx = RagIndex(self.cfg, logger=setup_logger("test.rag.hybrid", self.tmp / "logs" / "rag.log"))
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            stats = idx.index(embed=True)
            self.assertEqual(stats["mode"], "hybrid")
            self.assertGreater(stats["embedded_count"], 0)
            first_emb_count = stats["embedded_count"]

            # Incremental re-indexing with unchanged content skips re-embedding entirely
            ollama_calls.clear()
            stats2 = idx.index(embed=True)
            self.assertEqual(stats2["newly_embedded"], 0)
            self.assertEqual(stats2["embedded_count"], first_emb_count)
            self.assertEqual(len(ollama_calls), 0)

            # Query has zero lexical overlap with "IBAN swiftcorridor clearing..."
            hits = idx.search("cross-border remittance", limit=3, source_types=("wiki", "decisions"))
            self.assertEqual(hits[0]["retrieval_mode"], "hybrid")
            self.assertEqual(hits[0]["slug"], "banking-wire-rails")
            self.assertIsNotNone(hits[0]["semantic_rank"])

        self.assertTrue(any("/api/embeddings" in u for u in ollama_calls))
        # Audit log records retrieved chunk_ids and sources
        rag_log = (self.tmp / "logs" / "rag.log").read_text(encoding="utf-8")
        self.assertIn("RAG retrieval mode=hybrid", rag_log)
        self.assertIn(hits[0]["chunk_id"], rag_log)
        self.assertIn("wiki:Banking Wire Rails", rag_log)

    def test_degrades_cleanly_to_fts5_when_ollama_offline_and_logs_planner_retrieval(self) -> None:
        store = MemoryStore(self.cfg)
        store.remember(
            title="Offline Whisper Guard",
            content="Always verify faster-whisper base.en cache before cutting clips.",
            tags=["whisper", "clipper"],
            category="Concepts",
        )

        call_count = 0

        def fail_ollama(req, timeout=1.5):
            nonlocal call_count
            call_count += 1
            raise urllib.error.URLError("Connection refused")

        idx = RagIndex(self.cfg)
        with mock.patch("urllib.request.urlopen", side_effect=fail_ollama):
            stats = idx.index(embed=True)

        # Fail-fast probe: must NOT hammer Ollama for every chunk when unreachable
        self.assertEqual(call_count, 1)
        self.assertEqual(stats["mode"], "fts5_only")
        self.assertEqual(stats["embedded_count"], 0)
        self.assertGreaterEqual(stats["chunks_total"], 1)

        # Even if embeddings existed previously and Ollama goes down at query time, search degrades cleanly
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            hits = idx.search("faster-whisper cache", limit=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["retrieval_mode"], "fts5_only")
        self.assertEqual(hits[0]["slug"], "offline-whisper-guard")

        # Planner context retrieval uses RAG and logs auditable chunk IDs/sources in core.log + rag.log
        mock_brain = mock.MagicMock()
        mock_brain.ask_json.return_value = mock.MagicMock(
            ok=True,
            model="test",
            parsed_json={"summary": "Check whisper", "steps": [{"tool": "list_clips", "args": {}, "why": "check"}]},
        )
        core = JarvisCore(self.cfg, brain=mock_brain)
        core_log_file = self.tmp / "logs" / "core_audit.log"
        core_handler = logging.FileHandler(core_log_file, encoding="utf-8")
        core.logger.addHandler(core_handler)
        try:
            core.run_goal("Check faster-whisper cache")
        finally:
            core.logger.removeHandler(core_handler)
            core_handler.close()
        core_log = core_log_file.read_text(encoding="utf-8")
        self.assertIn("RAG retrieval mode=fts5_only", core_log)
        self.assertIn(hits[0]["chunk_id"], core_log)


if __name__ == "__main__":
    unittest.main()

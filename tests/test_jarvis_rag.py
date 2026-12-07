"""Offline unit tests for Stage 3 Hybrid SQLite RAG index, Ollama embeddings, RRF fusion, and fallback."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import urllib.error

from jarvis import project_status
from jarvis.brain import resolve_provider_health_path
from jarvis.core import JarvisCore
from jarvis.config import load_config, setup_logger
from jarvis.memory import MemoryStore
from jarvis.rag import RagIndex, chunk_markdown, consolidate_memory, rrf_fuse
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

    def test_nightly_consolidation_offline_bounded_and_idempotent(self) -> None:
        store = MemoryStore(self.cfg)
        store.remember(
            title="Outlier Task Strategy",
            content="Focus Arabic bilingual prompts in peak queue hours.",
            tags=["outlier", "arabic"],
            category="Learnings",
        )
        # Write 8 bounded actions including a synthetic token that must be redacted
        for i in range(8):
            append_action(
                action=f"job_step_{i}",
                risk_level="safe_local",
                status="ok" if i % 2 == 0 else "failed",
                detail={"step": i, "token": "gsk_supersecret_do_not_leak_12345"},
                cfg=self.cfg,
            )

        # Simulate providers cooling down in provider_health.json so consolidation must work deterministically offline
        now_dt = datetime(2026, 12, 7, 23, 50, 0, tzinfo=timezone.utc)
        health_path = resolve_provider_health_path(self.cfg)
        health_path.parent.mkdir(parents=True, exist_ok=True)
        future = now_dt.timestamp() + 600
        health_path.write_text(
            json.dumps(
                {
                    "gemini": {"date": "2026-12-07", "calls_today": 10, "consecutive_failures": 3, "cooldown_until_epoch": future},
                    "groq": {"date": "2026-12-07", "calls_today": 10, "consecutive_failures": 3, "cooldown_until_epoch": future},
                }
            ),
            encoding="utf-8",
        )

        # Bounded max_records=5 caps actions at 5 even though 8 exist
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not call LLM when cooling down")):
            res1 = consolidate_memory(self.cfg, max_records=5, now_dt=now_dt, embed=False)

        self.assertTrue(res1["consolidated"])
        self.assertEqual(res1["summary_mode"], "deterministic_fallback")
        self.assertEqual(res1["actions_count"], 5)
        note_path = Path(res1["note_path"])
        self.assertTrue(note_path.is_file())
        self.assertEqual(note_path.parent, self.tmp / "data" / "memory" / "wiki")
        note_txt = note_path.read_text(encoding="utf-8")
        self.assertIn("Memory Consolidation 2026-12-07", note_txt)
        self.assertIn("## Overview", note_txt)
        self.assertIn("## Consolidated Facts", note_txt)
        self.assertIn("## Action Audit Summary", note_txt)
        self.assertNotIn("gsk_supersecret_do_not_leak_12345", note_txt)

        # Immediate re-run without new records must be a no-op (no duplicate re-processing)
        res2 = store.consolidate(use_llm=False, now_dt=now_dt, embed=False)
        self.assertFalse(res2["consolidated"])
        self.assertEqual(res2["reason"], "no_new_records")

        # Adding 1 new action triggers another pass that appends ONLY the 1 new record
        append_action(
            action="follow_up_clip",
            risk_level="safe_local",
            status="ok",
            detail={"clip": "clip_final.mp4"},
            cfg=self.cfg,
        )
        res3 = consolidate_memory(self.cfg, use_llm=False, now_dt=datetime(2026, 12, 7, 23, 55, 0, tzinfo=timezone.utc), embed=False)
        self.assertTrue(res3["consolidated"])
        self.assertEqual(res3["actions_count"], 1)
        self.assertEqual(res3["facts_count"], 0)
        note_txt2 = note_path.read_text(encoding="utf-8")
        self.assertIn("follow_up_clip", note_txt2)
        self.assertEqual(note_txt2.count("# Memory Consolidation 2026-12-07"), 1)

    def test_status_surfaces_rag_stats_mode_and_updated_phase6_label(self) -> None:
        # Unindexed state must read cleanly without opening network connections
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("status must never touch network")):
            st_empty = project_status.collect_project_status(
                self.cfg,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
            )
        txt_empty = project_status.format_project_status(st_empty)
        self.assertIn("RAG memory: 0 chunks | mode=fts5-fallback (not indexed)", txt_empty)
        self.assertIn("Phase 6: Approval Gate & Executors (post_public active, high-risk fail-closed)", txt_empty)
        self.assertNotIn("Post-Approval Executors Pending", txt_empty)

        # After hybrid indexing + consolidation, status surfaces hybrid mode, chunk counts, and consolidation timestamp
        MemoryStore(self.cfg).remember(
            title="Status Visibility Note",
            content="Track RAG chunk counts and retrieval mode in status.",
            tags=["status", "rag"],
            category="Concepts",
        )
        idx = RagIndex(self.cfg)
        idx.index(embed=True, embed_fn=lambda _t: [0.6, 0.8])
        consolidate_memory(
            self.cfg,
            use_llm=False,
            now_dt=datetime(2026, 12, 7, 23, 50, 0, tzinfo=timezone.utc),
            embed=False,
        )

        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("status must never touch network")):
            st_ready = project_status.collect_project_status(
                self.cfg,
                skip_tests=True,
                test_count_override=0,
                meminfo_override={"total_mb": 14400, "free_mb": 3000, "available_mb": 4000},
            )
        self.assertEqual(st_ready["rag"]["mode"], "hybrid")
        self.assertGreater(st_ready["rag"]["chunks_total"], 0)
        self.assertGreater(st_ready["rag"]["embedded_chunks"], 0)
        txt_ready = project_status.format_project_status(st_ready)
        self.assertIn("RAG memory:", txt_ready)
        self.assertIn("mode=hybrid", txt_ready)
        self.assertIn("consolidated=2026-12-07T23:50:00+00:00", txt_ready)


if __name__ == "__main__":
    unittest.main()

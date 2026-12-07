"""Jarvis Second Brain memory: Karpathy Markdown Wiki + SQLite FTS5 in data/memory/.

Reuses the structure of ~/my-second-brain/CLAUDE.md (raw/, wiki/, index.md, log.md,
kebab-case YAML frontmatter pages with [[wikilinks]]) combined with lightweight
SQLite FTS5 full-text search (stdlib sqlite3, zero vector-DB/RAM bloat) and an
append-only facts.jsonl freshness ledger adapted from ~/jarvis-x/code/memory-bitemporal.js.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from jarvis.config import ensure_runtime_dirs, get_path, load_config
from jarvis.safety import append_action, redact_text

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FTS_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "for", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "should", "the", "to", "today",
    "what", "where", "which", "who", "with",
}
_SYNONYMS = {
    "earn": "income",
    "money": "income",
    "cash": "income",
    "dollar": "usd",
    "dollars": "usd",
    "gig": "gigs",
    "video": "clips",
    "clip": "clips",
    "disk": "hardware",
    "ram": "hardware",
}

DEFAULT_INDEX_HEADER = """# Jarvis Memory Index

Short catalog of knowledge pages maintained by Jarvis. Read or search this index before planning.

## Entities

## Concepts

## Goals

## Learnings

## Sources
"""

DEFAULT_LOG_HEADER = """# Jarvis Memory Log

Chronological, append-only operation log (`## [YYYY-MM-DD] <op> | <title>`).

---
"""


def slugify(text: str) -> str:
    """Convert a title into a filesystem-safe kebab-case slug."""
    cleaned = _SLUG_RE.sub("-", str(text).strip().lower()).strip("-")
    if cleaned:
        return cleaned[:72]
    # Non-ASCII titles (e.g. Arabic-only) get a deterministic hex suffix.
    return f"note-{abs(hash(text)) % 10_000_000:07d}"


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    if not raw_text.startswith("---\n"):
        return {}, raw_text
    end_idx = raw_text.find("\n---\n", 4)
    if end_idx == -1:
        return {}, raw_text
    fm_block = raw_text[4:end_idx]
    body = raw_text[end_idx + 5 :]
    meta: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" not in line or line.lstrip().startswith("-"):
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, body


class MemoryStore:
    """Persistent Markdown wiki + SQLite FTS5 store under data/memory/."""

    def __init__(self, cfg: dict[str, Any] | None = None, *, seed_defaults: bool = True):
        self.cfg = cfg or load_config()
        ensure_runtime_dirs(self.cfg)
        self.root = get_path(self.cfg, "memory_dir")
        self.raw_dir = self.root / "raw"
        self.wiki_dir = self.root / "wiki"
        self.index_path = self.root / "index.md"
        self.log_path = self.root / "log.md"
        self.facts_path = self.root / "facts.jsonl"
        self.db_path = self.root / "memory.sqlite"
        self.ensure_initialized(seed_defaults=seed_defaults)

    def ensure_initialized(self, *, seed_defaults: bool = True) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.wiki_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.is_file():
            self.index_path.write_text(DEFAULT_INDEX_HEADER, encoding="utf-8")
        if not self.log_path.is_file():
            self.log_path.write_text(DEFAULT_LOG_HEADER, encoding="utf-8")
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pages (
                        slug TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        category TEXT NOT NULL,
                        tags TEXT NOT NULL,
                        sources TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        path TEXT NOT NULL,
                        volatility TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS wiki_fts USING fts5(
                        slug UNINDEXED,
                        title,
                        tags,
                        body
                    )
                    """
                )
        if seed_defaults and not any(self.wiki_dir.glob("*.md")):
            self._seed_initial_knowledge()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _seed_initial_knowledge(self) -> None:
        self.remember(
            title="Jarvis Identity and Mission",
            content=(
                "Jarvis is an autonomous Chromebook assistant running under ~/jarvis. "
                "Mission: obey user rules, stay light on 14 GB RAM / 0 swap / disk, "
                "keep secrets strictly in ~/.config/jarvis/.env, queue any outward action in "
                "approvals/pending/, prioritize income generation (voice first, text second), "
                "and halt immediately when ~/jarvis/STOP exists."
            ),
            tags=["identity", "mission", "rules"],
            category="Concepts",
            source="system:bootstrap",
            volatility="stable",
            log_action=False,
        )
        self.remember(
            title="Top Income Priorities",
            content=(
                "1) Fastest USD cash flow: bilingual AI training (Outlier Arabic $7.50-$12.50/hr, "
                "Mindrift $8-$15/hr), regional micro-gigs (Khamsat/Mostaql $5-$50/gig), and low-fee "
                "USD payout routing (Cenoa, Elevate Pay, Grey). "
                "2) Short-form clip production targeting Whop Content Rewards ($0.75-$2.50 CPM, 0 followers needed), "
                "TikTok, and YouTube Shorts behind manual approval. "
                "3) B2B outbound lead-gen & n8n/Jarvis automation retainers ($400-$750/mo)."
            ),
            tags=["income", "priorities", "outlier", "clips", "leads"],
            category="Goals",
            source="system:progress-audit",
            volatility="slow",
            log_action=False,
        )
        self.remember(
            title="Chromebook Runtime Constraints",
            content=(
                "Host container runs Debian on x86_64 with ~14 GB total RAM, 0 swap, no discrete GPU, "
                "and ~9.8 GB free disk. Avoid heavy resident 7B+ local models or un-capped workers; "
                "use Groq free models (openai/gpt-oss-120b, llama-3.3-70b-versatile), faster-whisper tiny/base, "
                "and Piper ONNX TTS."
            ),
            tags=["chromebook", "hardware", "ram", "constraints"],
            category="Entities",
            source="system:hardware-audit",
            volatility="slow",
            log_action=False,
        )

    def _append_log(self, op: str, title: str, detail: str) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        entry = f"\n## [{today}] {op} | {redact_text(title)}\n\n{redact_text(detail).strip()}\n"
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)

    def _update_index(self, slug: str, category: str, summary: str) -> None:
        cat = category if category in {"Entities", "Concepts", "Goals", "Learnings", "Sources"} else "Learnings"
        entry_line = f"- [[{slug}]] — {redact_text(summary)[:120]}"
        text = self.index_path.read_text(encoding="utf-8") if self.index_path.is_file() else DEFAULT_INDEX_HEADER

        lines = [ln for ln in text.splitlines() if not ln.startswith(f"- [[{slug}]] ")]
        section_header = f"## {cat}"
        if section_header not in lines:
            lines.extend(["", section_header, entry_line])
        else:
            idx = lines.index(section_header)
            insert_at = idx + 1
            while insert_at < len(lines) and not lines[insert_at].startswith("## "):
                insert_at += 1
            lines.insert(insert_at, entry_line)

        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)

    def ingest_raw(self, title: str, raw_text: str, *, slug: str | None = None) -> Path:
        """Store an immutable source document under data/memory/raw/ (never overwrites existing)."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        base_slug = slug or slugify(title)
        candidate = self.raw_dir / f"{today}-{base_slug}.md"
        counter = 2
        while candidate.exists():
            candidate = self.raw_dir / f"{today}-{base_slug}-{counter}.md"
            counter += 1
        candidate.write_text(redact_text(raw_text).rstrip() + "\n", encoding="utf-8")
        self._append_log("ingest", title, f"Stored immutable raw source `{candidate.name}`.")
        return candidate

    def remember(
        self,
        title: str,
        content: str,
        *,
        tags: list[str] | None = None,
        source: str = "jarvis.memory",
        related: list[str] | None = None,
        category: str = "Learnings",
        volatility: str = "fast",
        slug: str | None = None,
        log_action: bool = True,
    ) -> dict[str, Any]:
        """Write/update a wiki page, refresh index.md + log.md + facts.jsonl, and update FTS5."""
        safe_title = redact_text(title).strip() or "Untitled Memory"
        safe_content = redact_text(content).strip()
        if not safe_content:
            raise ValueError("Memory content must not be empty")

        page_slug = slug or slugify(safe_title)
        tag_list = [str(t).strip().lower() for t in (tags or ["learning"]) if str(t).strip()]
        related_links = [f"[[{slugify(r)}]]" for r in (related or [])]
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        vol = volatility if volatility in {"stable", "slow", "fast", "scheduled"} else "fast"

        page_path = self.wiki_dir / f"{page_slug}.md"
        first_sentence = safe_content.splitlines()[0].strip()
        if len(first_sentence) > 110:
            first_sentence = first_sentence[:107] + "..."

        frontmatter_lines = [
            "---",
            f"title: {safe_title}",
            f"category: {category}",
            f"tags: [{', '.join(tag_list)}]",
            "sources:",
            f"  - {redact_text(source)}",
            f"related: {', '.join(related_links) if related_links else 'none'}",
            f"volatility: {vol}",
            f"last_updated: {today}",
            "---",
            "",
            f"# {safe_title}",
            "",
            safe_content,
            "",
        ]
        existed = page_path.exists()
        page_text = "\n".join(frontmatter_lines)
        page_path.write_text(page_text, encoding="utf-8")

        self._update_index(page_slug, category, first_sentence)
        self._append_log("update" if existed else "ingest", safe_title, f"Updated `wiki/{page_slug}.md` (tags: {', '.join(tag_list)}).")

        fact_row = {
            "recorded_at": now_iso,
            "valid_from": now_iso,
            "valid_to": "9999-12-31T23:59:59Z",
            "slug": page_slug,
            "title": safe_title,
            "summary": first_sentence,
            "volatility": vol,
            "source": redact_text(source),
        }
        with self.facts_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(fact_row, ensure_ascii=False) + "\n")

        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO pages (slug, title, category, tags, sources, summary, path, volatility, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(slug) DO UPDATE SET
                        title=excluded.title,
                        category=excluded.category,
                        tags=excluded.tags,
                        sources=excluded.sources,
                        summary=excluded.summary,
                        path=excluded.path,
                        volatility=excluded.volatility,
                        updated_at=excluded.updated_at
                    """,
                    (
                        page_slug,
                        safe_title,
                        category,
                        " ".join(tag_list),
                        redact_text(source),
                        first_sentence,
                        str(page_path),
                        vol,
                        now_iso,
                    ),
                )
                conn.execute("DELETE FROM wiki_fts WHERE slug = ?", (page_slug,))
                conn.execute(
                    "INSERT INTO wiki_fts (slug, title, tags, body) VALUES (?, ?, ?, ?)",
                    (page_slug, safe_title, " ".join(tag_list), safe_content),
                )

        if log_action:
            append_action(
                action="memory_remember",
                risk_level="safe_local",
                status="ok",
                detail={"slug": page_slug, "title": safe_title, "category": category},
                cfg=self.cfg,
            )

        self._sync_rag_index()
        return {"slug": page_slug, "title": safe_title, "path": str(page_path), "updated_at": now_iso}

    def _sync_rag_index(self) -> None:
        rag_cfg = (self.cfg.get("memory") or {}).get("rag") or {}
        if not rag_cfg.get("enabled", True):
            return
        try:
            from jarvis.rag import RagIndex

            RagIndex(self.cfg).index(embed=False)
        except Exception:
            pass

    def reindex(self) -> int:
        """Rebuild the SQLite FTS5 index directly from all Markdown files in data/memory/wiki/."""
        count = 0
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM pages")
                conn.execute("DELETE FROM wiki_fts")
                for md_path in sorted(self.wiki_dir.glob("*.md")):
                    raw = md_path.read_text(encoding="utf-8", errors="replace")
                    meta, body = _parse_frontmatter(raw)
                    slug = md_path.stem
                    title = meta.get("title", slug.replace("-", " ").title())
                    category = meta.get("category", "Learnings")
                    tags_raw = meta.get("tags", "").strip("[] ")
                    tags_clean = " ".join(t.strip() for t in tags_raw.split(",") if t.strip())
                    vol = meta.get("volatility", "fast")
                    updated = meta.get("last_updated", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
                    summary = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("# ")), title)[:120]
                    conn.execute(
                        """
                        INSERT INTO pages (slug, title, category, tags, sources, summary, path, volatility, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (slug, title, category, tags_clean, "wiki", summary, str(md_path), vol, updated),
                    )
                    conn.execute(
                        "INSERT INTO wiki_fts (slug, title, tags, body) VALUES (?, ?, ?, ?)",
                        (slug, title, tags_clean, body.strip()),
                    )
                    count += 1
        self._sync_rag_index()
        return count

    def recall(self, query: str, *, limit: int | None = None) -> list[dict[str, Any]]:
        """Query SQLite FTS5 memory, returning ranked matches (or latest notes when query is empty)."""
        max_hits = int(limit or self.cfg.get("memory", {}).get("max_recall_results", 5))
        raw_tokens = _FTS_TOKEN_RE.findall(str(query or "").strip())
        tokens: list[str] = []
        seen: set[str] = set()
        for tok in raw_tokens:
            low = tok.lower()
            if low in _STOPWORDS and len(raw_tokens) > 1:
                continue
            for cand in (tok, _SYNONYMS.get(low)):
                if cand and cand.lower() not in seen:
                    seen.add(cand.lower())
                    tokens.append(cand)
        if not tokens and raw_tokens:
            tokens = raw_tokens[:4]

        with closing(self._connect()) as conn:
            if not tokens:
                rows = conn.execute(
                    "SELECT slug, title, category, tags, summary, path, updated_at FROM pages ORDER BY updated_at DESC LIMIT ?",
                    (max_hits,),
                ).fetchall()
                return [dict(r) for r in rows]

            fts_expr = " OR ".join(f'"{tok}"' for tok in tokens[:10])
            rows = conn.execute(
                """
                SELECT p.slug, p.title, p.category, p.tags, p.summary, p.path, p.updated_at,
                       bm25(wiki_fts) AS rank,
                       snippet(wiki_fts, 3, '[', ']', '...', 18) AS snippet
                FROM wiki_fts
                JOIN pages p ON p.slug = wiki_fts.slug
                WHERE wiki_fts MATCH ?
                ORDER BY rank ASC, p.updated_at DESC
                LIMIT ?
                """,
                (fts_expr, max_hits),
            ).fetchall()

            if not rows:
                like_term = f"%{tokens[0]}%"
                rows = conn.execute(
                    """
                    SELECT slug, title, category, tags, summary, path, updated_at,
                           summary AS snippet
                    FROM pages
                    WHERE title LIKE ? OR tags LIKE ? OR summary LIKE ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (like_term, like_term, like_term, max_hits),
                ).fetchall()

            return [dict(r) for r in rows]

    def recall_as_context(
        self,
        query: str,
        *,
        limit: int = 4,
        max_chars: int = 2400,
        logger: logging.Logger | None = None,
    ) -> str:
        """Render matching memory/RAG chunks into a concise prompt block and log retrieved sources."""
        rag_cfg = (self.cfg.get("memory") or {}).get("rag") or {}
        if rag_cfg.get("enabled", True):
            try:
                from jarvis.rag import RagIndex, get_rag_status

                rag = RagIndex(self.cfg)
                if get_rag_status(self.cfg).get("chunks_total", 0) == 0:
                    rag.index(embed=False)
                active_logger = logger
                if active_logger is None:
                    core_log = logging.getLogger("jarvis.core")
                    if core_log.handlers:
                        active_logger = core_log
                rag_hits = rag.search(query, limit=limit, log_retrieval=True, logger=active_logger)
                if rag_hits:
                    blocks: list[str] = []
                    used = 0
                    for item in rag_hits:
                        excerpt = " ".join(str(item.get("content") or "").split())[:350]
                        src_type = str(item.get("source_type") or "rag")
                        slug = str(item.get("slug") or "").strip()
                        title = str(item.get("title") or "").strip()
                        heading = str(item.get("heading_path") or "").strip()
                        if src_type == "wiki" and slug:
                            block = f"- [{slug}] {title} ({heading}): {excerpt}"
                        else:
                            block = f"- [{src_type}:{item['chunk_id']}] {heading}: {excerpt}"
                        if used + len(block) + 1 > max_chars:
                            break
                        blocks.append(block)
                        used += len(block) + 1
                    if blocks:
                        return "\n".join(blocks)
            except Exception:
                pass

        hits = self.recall(query, limit=limit)
        if not hits:
            return ""
        chunks: list[str] = []
        used = 0
        for item in hits:
            page_path = Path(item["path"])
            excerpt = ""
            if page_path.is_file():
                _, body = _parse_frontmatter(page_path.read_text(encoding="utf-8", errors="replace"))
                excerpt = " ".join(ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("# "))[:350]
            block = f"- [{item['slug']}] {item['title']}: {excerpt or item.get('summary', '')}"
            if used + len(block) + 1 > max_chars:
                break
            chunks.append(block)
            used += len(block) + 1
        return "\n".join(chunks)

    def record_task_outcome(
        self,
        *,
        goal: str,
        plan: dict[str, Any],
        results: list[dict[str, Any]],
        status: str,
    ) -> dict[str, Any] | None:
        """Write a concise learning entry summarizing a completed or approval-blocked goal."""
        if status == "halted":
            return None
        step_lines = [
            f"- {r.get('tool')}: status={r.get('status')} ok={r.get('ok')}"
            for r in results
        ]
        summary_body = (
            f"Goal: {goal}\n"
            f"Planner source: {plan.get('source', 'unknown')} (model={plan.get('model')})\n"
            f"Final status: {status}\n\n"
            "Execution trace:\n" + ("\n".join(step_lines) if step_lines else "- (no steps)")
        )
        return self.remember(
            title=f"Outcome: {goal[:60]}",
            content=summary_body,
            tags=["outcome", status],
            source="jarvis.core",
            category="Learnings",
            volatility="fast",
            log_action=False,
        )

    def consolidate(
        self,
        *,
        max_records: int | None = None,
        brain: Any = None,
        use_llm: bool = True,
        embed: bool = False,
        now_dt: datetime | None = None,
    ) -> dict[str, Any]:
        """Consolidate recent unconsolidated facts/actions/logs into a dated wiki note."""
        from jarvis.rag import consolidate_memory

        return consolidate_memory(
            self.cfg,
            max_records=max_records,
            brain=brain,
            use_llm=use_llm,
            embed=embed,
            now_dt=now_dt,
        )

    def get_stats(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pages").fetchone()
            page_count = int(row["cnt"]) if row else 0
        raw_count = len(list(self.raw_dir.glob("*"))) if self.raw_dir.is_dir() else 0
        return {
            "memory_dir": str(self.root),
            "wiki_pages": page_count,
            "raw_sources": raw_count,
            "sqlite_db": str(self.db_path),
            "index_md": str(self.index_path),
            "log_md": str(self.log_path),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Second Brain Markdown + FTS5 Memory")
    parser.add_argument("--init", action="store_true", help="Initialize memory wiki and FTS5 index")
    parser.add_argument("--stats", action="store_true", help="Show memory statistics")
    parser.add_argument("--reindex", action="store_true", help="Rebuild FTS5 index from wiki/*.md")
    parser.add_argument("--remember", type=str, help="Title of a note to remember")
    parser.add_argument("--body", type=str, default="", help="Content for --remember")
    parser.add_argument("--tags", type=str, default="learning", help="Comma-separated tags for --remember")
    parser.add_argument("--recall", type=str, help="Search FTS5 memory for a query")
    parser.add_argument("--limit", type=int, default=5, help="Max results for --recall")
    args = parser.parse_args(argv)

    store = MemoryStore()
    if args.reindex:
        n = store.reindex()
        print(json.dumps({"reindexed_pages": n}, indent=2))
        return 0
    if args.remember:
        if not args.body.strip():
            parser.error("--body is required with --remember")
        res = store.remember(
            title=args.remember,
            content=args.body,
            tags=[t.strip() for t in args.tags.split(",") if t.strip()],
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.recall is not None:
        print(json.dumps(store.recall(args.recall, limit=args.limit), indent=2))
        return 0
    if args.init or args.stats:
        print(json.dumps(store.get_stats(), indent=2))
        return 0

    print(json.dumps(store.get_stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Hybrid local SQLite RAG index with Ollama embeddings, FTS5 fallback, RRF fusion, and consolidation.

Indexes Markdown wiki pages (data/memory/wiki/*.md), DECISIONS.md, facts.jsonl, and
logs/actions.jsonl into data/rag.sqlite cleanly using stdlib sqlite3/urllib.request/json
(with optional numpy acceleration). Never crashes or blocks when Ollama is unavailable.
"""

from __future__ import annotations

import argparse
from array import array
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import socket
from typing import Any, Callable
import urllib.error
import urllib.request
import sqlite3

from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger
from jarvis.safety import redact_text, sanitize_record

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional optimization
    _np = None

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_RAG_DB = "rag.sqlite"
DEFAULT_TIMEOUT_SECONDS = 3.0
DEFAULT_CHUNK_MAX_CHARS = 850
DEFAULT_RRF_K = 60
DEFAULT_CONSOLIDATION_MAX_RECORDS = 40

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DECISION_ITEM_RE = re.compile(r"^(\d+\.\s+\*\*[^*]+?\*\*:?.*)$")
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


def _rag_cfg(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    raw = (config.get("memory") or {}).get("rag")
    return dict(raw) if isinstance(raw, dict) else {}


def resolve_rag_db_path(cfg: dict[str, Any] | None = None) -> Path:
    """Resolve data/rag.sqlite (respecting test _resolved_paths overrides)."""
    config = cfg or load_config()
    resolved = config.get("_resolved_paths")
    if isinstance(resolved, dict) and resolved.get("rag_db"):
        return Path(resolved["rag_db"])
    rag_cfg = _rag_cfg(config)
    filename = str(rag_cfg.get("db_filename") or DEFAULT_RAG_DB).strip() or DEFAULT_RAG_DB
    return get_path(config, "data_dir") / filename


def _rag_logger(cfg: dict[str, Any]) -> logging.Logger:
    return setup_logger("jarvis.rag", get_path(cfg, "logs_dir") / "rag.log")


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


def _split_long_paragraphs(text: str, max_chars: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    parts: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in paragraphs:
        if len(para) > max_chars:
            if cur:
                parts.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            start = 0
            while start < len(para):
                piece = para[start : start + max_chars].strip()
                if piece:
                    parts.append(piece)
                start += max_chars
            continue
        add_len = len(para) + (2 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            parts.append("\n\n".join(cur))
            cur = [para]
            cur_len = len(para)
        else:
            cur.append(para)
            cur_len += add_len
    if cur:
        parts.append("\n\n".join(cur))
    return parts


def _make_chunk_id(source_type: str, source_key: str, ordinal: int, content_hash: str) -> str:
    raw = f"{source_type}|{source_key}|{ordinal}|{content_hash}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def chunk_markdown(
    raw_text: str,
    *,
    source_type: str,
    source_path: Path | str,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    default_title: str = "",
    slug: str = "",
) -> list[dict[str, Any]]:
    """Chunk Markdown text into heading-aware segments preserving path and metadata."""
    meta, body = _parse_frontmatter(raw_text)
    doc_title = redact_text(meta.get("title") or default_title or Path(source_path).stem, preserve_home=True).strip()
    tags_raw = meta.get("tags", "").strip("[] ")
    tags_clean = " ".join(t.strip() for t in tags_raw.split(",") if t.strip())
    safe_source = redact_text(str(source_path), preserve_home=True)

    sections: list[tuple[list[str], list[str]]] = []
    stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_fence = False

    def _current_path() -> list[str]:
        if stack:
            return [h for _, h in stack]
        return [doc_title] if doc_title else [Path(source_path).name]

    def _flush() -> None:
        nonlocal current_lines
        joined = "\n".join(current_lines).strip()
        current_lines = []
        if joined:
            sections.append((_current_path(), [joined]))

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        hm = None if in_fence else _HEADING_RE.match(line)
        if hm:
            _flush()
            level = len(hm.group(1))
            heading = redact_text(hm.group(2), preserve_home=True).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            continue

        dm = None if in_fence else (_DECISION_ITEM_RE.match(line) if source_type == "decisions" else None)
        if dm:
            _flush()
            while stack and stack[-1][0] >= 7:
                stack.pop()
            label = re.sub(r"\*\*([^*]+)\*\*", r"\1", dm.group(1)).strip().rstrip(":")
            stack.append((7, redact_text(label[:90], preserve_home=True)))
            current_lines.append(line)
            continue

        current_lines.append(line)

    _flush()
    if not sections and doc_title:
        sections = [([doc_title], [doc_title])]

    chunks: list[dict[str, Any]] = []
    ordinal = 0
    for path_parts, raw_blocks in sections:
        heading_path = " > ".join(p for p in path_parts if p) or doc_title or Path(source_path).name
        if doc_title and not heading_path.lower().startswith(doc_title.lower()):
            heading_path = f"{doc_title} > {heading_path}"
        for part_text in _split_long_paragraphs("\n\n".join(raw_blocks), max_chars):
            safe_content = redact_text(part_text, preserve_home=True).strip()
            if not safe_content:
                continue
            c_hash = hashlib.sha256(f"{heading_path}\n{safe_content}".encode("utf-8")).hexdigest()
            chunk_id = _make_chunk_id(source_type, safe_source, ordinal, c_hash)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source_type": source_type,
                    "source_path": safe_source,
                    "heading_path": heading_path,
                    "title": doc_title or heading_path,
                    "slug": slug,
                    "tags": tags_clean,
                    "content": safe_content,
                    "content_hash": c_hash,
                    "updated_at": meta.get("last_updated") or "",
                    "metadata": {
                        "source_type": source_type,
                        "source_path": safe_source,
                        "heading_path": heading_path,
                        "title": doc_title,
                        "slug": slug,
                        "category": meta.get("category", ""),
                        "volatility": meta.get("volatility", ""),
                        "last_updated": meta.get("last_updated", ""),
                        "part": ordinal,
                    },
                }
            )
            ordinal += 1
    return chunks


def _read_jsonl_tail(path: Path, max_lines: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    buf: deque[str] = deque(maxlen=max(1, max_lines))
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                buf.append(line)
    rows: list[dict[str, Any]] = []
    for line in buf:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(sanitize_record(obj, preserve_home=True))
    return rows


def chunk_jsonl(
    path: Path,
    *,
    source_type: str,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    max_lines: int = 800,
) -> list[dict[str, Any]]:
    """Chunk facts.jsonl or actions.jsonl into searchable, redacted RAG records."""
    rows = _read_jsonl_tail(path, max_lines=max_lines)
    if not rows:
        return []
    safe_source = redact_text(str(path), preserve_home=True)
    chunks: list[dict[str, Any]] = []
    ordinal = 0

    for row in rows:
        if source_type == "facts":
            ts = str(row.get("recorded_at") or row.get("valid_from") or "")
            slug = str(row.get("slug") or "")
            title = str(row.get("title") or slug or "fact")
            summary = str(row.get("summary") or "")
            src = str(row.get("source") or "")
            vol = str(row.get("volatility") or "")
            heading = f"facts.jsonl > {slug or title}"
            text = f"[{ts}] {title} (slug={slug}, volatility={vol}, source={src}): {summary}".strip()
            tags = f"fact {slug} {vol}".strip()
        else:
            ts = str(row.get("timestamp") or "")
            action = str(row.get("action") or "action")
            status = str(row.get("status") or "ok")
            risk = str(row.get("risk_level") or "unknown")
            actor = str(row.get("actor") or "")
            detail_txt = json.dumps(row.get("detail") or {}, ensure_ascii=False, sort_keys=True)
            slug = ""
            title = f"{action} ({status})"
            heading = f"actions.jsonl > {action} | {status}"
            text = f"[{ts}] action={action} status={status} risk={risk} actor={actor}: {detail_txt}".strip()
            tags = f"action {action} {status} {risk}".strip()

        safe_content = redact_text(text, preserve_home=True)[:max_chars]
        c_hash = hashlib.sha256(f"{heading}\n{safe_content}".encode("utf-8")).hexdigest()
        chunk_id = _make_chunk_id(source_type, safe_source, ordinal, c_hash)
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source_type": source_type,
                "source_path": safe_source,
                "heading_path": heading,
                "title": title,
                "slug": slug,
                "tags": tags,
                "content": safe_content,
                "content_hash": c_hash,
                "updated_at": ts,
                "metadata": {
                    "source_type": source_type,
                    "source_path": safe_source,
                    "heading_path": heading,
                    "title": title,
                    "slug": slug,
                    "timestamp": ts,
                    "part": ordinal,
                },
            }
        )
        ordinal += 1
    return chunks


def _pack_vector(vec: list[float]) -> bytes:
    return array("f", [float(x) for x in vec]).tobytes()


def _unpack_vector(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity safely using numpy if present or pure stdlib math."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    if _np is not None:
        a = _np.asarray(vec_a, dtype=float)
        b = _np.asarray(vec_b, dtype=float)
        denom = float(_np.linalg.norm(a) * _np.linalg.norm(b))
        if denom <= 0.0:
            return 0.0
        return float(_np.dot(a, b) / denom)
    dot = math.fsum(x * y for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(x * x for x in vec_a))
    norm_b = math.sqrt(math.fsum(y * y for y in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_ollama_vector(payload: Any) -> list[float] | None:
    if not isinstance(payload, dict):
        return None
    vec: Any = None
    if isinstance(payload.get("embeddings"), list) and payload["embeddings"]:
        vec = payload["embeddings"][0]
    elif isinstance(payload.get("embedding"), list):
        vec = payload["embedding"]
    if not isinstance(vec, list) or not vec:
        return None
    try:
        out = [float(x) for x in vec]
    except (TypeError, ValueError):
        return None
    return out if any(x != 0.0 for x in out) else None


def embed_text_ollama(
    text: str,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_EMBED_MODEL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    urlopen_fn: Callable[..., Any] | None = None,
) -> tuple[list[float] | None, str | None]:
    """Request an embedding vector from local Ollama HTTP API; return (vec, error_or_None)."""
    caller = urlopen_fn or urllib.request.urlopen
    clean_base = base_url.rstrip("/")
    if clean_base.endswith("/api/embeddings"):
        attempts = [
            (clean_base, {"model": model, "prompt": text}),
            (clean_base[:-len("/api/embeddings")] + "/api/embed", {"model": model, "input": text}),
        ]
    elif clean_base.endswith("/api/embed"):
        attempts = [
            (clean_base, {"model": model, "input": text}),
            (clean_base[:-len("/api/embed")] + "/api/embeddings", {"model": model, "prompt": text}),
        ]
    else:
        attempts = [
            (f"{clean_base}/api/embeddings", {"model": model, "prompt": text}),
            (f"{clean_base}/api/embed", {"model": model, "input": text}),
        ]
    last_err: str | None = None
    for idx, (url, body_obj) in enumerate(attempts):
        req = urllib.request.Request(
            url,
            data=json.dumps(body_obj).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "Jarvis/1.0"},
        )
        try:
            with caller(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            vec = _extract_ollama_vector(parsed)
            if vec is None:
                return None, "Ollama returned empty or invalid embedding payload"
            return vec, None
        except urllib.error.HTTPError as exc:
            last_err = f"Ollama HTTP {exc.code}"
            if exc.code == 404 and idx == 0:
                continue
            return None, last_err
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, json.JSONDecodeError, ValueError) as exc:
            return None, redact_text(f"{type(exc).__name__}: {exc}")[:160]
    return None, last_err or "Ollama embedding failed"


def _build_fts_tokens(query: str) -> list[str]:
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
    return tokens


def rrf_fuse(
    fts_hits: list[dict[str, Any]],
    semantic_hits: list[dict[str, Any]],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fuse FTS5 keyword results and vector similarity results via Reciprocal Rank Fusion."""
    merged: dict[str, dict[str, Any]] = {}
    rrf_k = max(1, int(k))

    for rank, hit in enumerate(fts_hits, start=1):
        cid = str(hit["chunk_id"])
        rec = dict(hit)
        rec["fts_rank"] = rank
        rec.setdefault("semantic_rank", None)
        rec.setdefault("semantic_score", 0.0)
        rec["rrf_score"] = 1.0 / (rrf_k + rank)
        merged[cid] = rec

    for rank, hit in enumerate(semantic_hits, start=1):
        cid = str(hit["chunk_id"])
        contrib = 1.0 / (rrf_k + rank)
        if cid in merged:
            merged[cid]["semantic_rank"] = rank
            merged[cid]["semantic_score"] = float(hit.get("semantic_score") or 0.0)
            merged[cid]["rrf_score"] = float(merged[cid]["rrf_score"]) + contrib
        else:
            rec = dict(hit)
            rec["fts_rank"] = None
            rec["semantic_rank"] = rank
            rec["semantic_score"] = float(hit.get("semantic_score") or 0.0)
            rec["rrf_score"] = contrib
            merged[cid] = rec

    ordered = sorted(
        merged.values(),
        key=lambda item: (
            -float(item.get("rrf_score") or 0.0),
            -float(item.get("semantic_score") or 0.0),
            str(item.get("chunk_id") or ""),
        ),
    )
    return ordered[: max(1, int(limit))]


class RagIndex:
    """Local SQLite hybrid RAG store with Ollama embeddings + FTS5 + RRF."""

    def __init__(self, cfg: dict[str, Any] | None = None, *, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg or load_config()
        ensure_runtime_dirs(self.cfg)
        self.logger = logger or _rag_logger(self.cfg)
        self.rag_cfg = _rag_cfg(self.cfg)
        self.db_path = resolve_rag_db_path(self.cfg)
        self.ollama_url = str(self.rag_cfg.get("ollama_url") or DEFAULT_OLLAMA_URL).rstrip("/")
        self.embed_model = str(self.rag_cfg.get("embed_model") or DEFAULT_EMBED_MODEL)
        self.timeout_seconds = float(self.rag_cfg.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
        self.chunk_max_chars = int(self.rag_cfg.get("chunk_max_chars", DEFAULT_CHUNK_MAX_CHARS))
        self.rrf_k = int(self.rag_cfg.get("rrf_k", DEFAULT_RRF_K))
        self.default_top_k = int(self.rag_cfg.get("hybrid_top_k", 5))
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        source_type TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        heading_path TEXT NOT NULL,
                        title TEXT NOT NULL,
                        slug TEXT NOT NULL,
                        tags TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        embedding_blob BLOB,
                        embedding_dim INTEGER NOT NULL DEFAULT 0,
                        embedding_model TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
                        chunk_id UNINDEXED,
                        title,
                        heading_path,
                        tags,
                        content
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO rag_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _get_meta(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM rag_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def collect_source_chunks(self) -> list[dict[str, Any]]:
        """Collect chunks from wiki pages, DECISIONS.md, facts.jsonl, and logs/actions.jsonl."""
        chunks: list[dict[str, Any]] = []
        memory_dir = get_path(self.cfg, "memory_dir")
        wiki_dir = memory_dir / "wiki"
        if wiki_dir.is_dir():
            for md_path in sorted(wiki_dir.glob("*.md")):
                raw = md_path.read_text(encoding="utf-8", errors="replace")
                chunks.extend(
                    chunk_markdown(
                        raw,
                        source_type="wiki",
                        source_path=md_path,
                        max_chars=self.chunk_max_chars,
                        slug=md_path.stem,
                    )
                )

        decisions_path = get_path(self.cfg, "jarvis_home") / "DECISIONS.md"
        if decisions_path.is_file():
            raw_dec = decisions_path.read_text(encoding="utf-8", errors="replace")
            chunks.extend(
                chunk_markdown(
                    raw_dec,
                    source_type="decisions",
                    source_path=decisions_path,
                    max_chars=self.chunk_max_chars,
                    default_title="DECISIONS",
                )
            )

        data_dir = get_path(self.cfg, "data_dir")
        logs_dir = get_path(self.cfg, "logs_dir")
        seen_paths: set[Path] = set()
        for src_type, candidates in (
            ("facts", (memory_dir / "facts.jsonl", data_dir / "facts.jsonl")),
            ("actions", (logs_dir / "actions.jsonl", data_dir / "actions.jsonl")),
        ):
            for cand in candidates:
                resolved_p = cand.resolve()
                if resolved_p in seen_paths or not cand.is_file():
                    continue
                seen_paths.add(resolved_p)
                chunks.extend(chunk_jsonl(cand, source_type=src_type, max_chars=self.chunk_max_chars))
        return chunks

    def index(
        self,
        *,
        embed: bool = True,
        embed_fn: Callable[[str], list[float] | None] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Rebuild or update chunks/FTS5 and optionally generate Ollama embeddings with graceful fallback."""
        chunks = self.collect_source_chunks()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with closing(self._connect()) as conn:
            existing_rows = conn.execute(
                "SELECT chunk_id, content_hash, embedding_blob, embedding_dim, embedding_model FROM rag_chunks"
            ).fetchall()
            cached_embeddings: dict[str, tuple[str, bytes, int, str]] = {}
            for r in existing_rows:
                if r["embedding_blob"]:
                    cached_embeddings[str(r["chunk_id"])] = (
                        str(r["content_hash"]),
                        bytes(r["embedding_blob"]),
                        int(r["embedding_dim"] or 0),
                        str(r["embedding_model"] or ""),
                    )

            with conn:
                conn.execute("DELETE FROM rag_chunks")
                conn.execute("DELETE FROM rag_fts")

                newly_embedded = 0
                ollama_ok = False
                ollama_failed = False
                ollama_err = ""

                for ch in chunks:
                    cid = ch["chunk_id"]
                    c_hash = ch["content_hash"]
                    blob: bytes | None = None
                    dim = 0
                    model_used = ""

                    cached = cached_embeddings.get(cid)
                    if cached and cached[0] == c_hash and cached[3] == self.embed_model:
                        blob, dim, model_used = cached[1], cached[2], cached[3]
                        ollama_ok = True
                    elif embed and not ollama_failed:
                        if embed_fn is not None:
                            try:
                                vec = embed_fn(ch["content"])
                                err = None if vec else "embed_fn returned None"
                            except Exception as exc:
                                vec, err = None, redact_text(str(exc))
                        else:
                            vec, err = embed_text_ollama(
                                ch["content"],
                                base_url=self.ollama_url,
                                model=self.embed_model,
                                timeout=self.timeout_seconds,
                                urlopen_fn=urlopen_fn,
                            )
                        if vec:
                            blob = _pack_vector(vec)
                            dim = len(vec)
                            model_used = self.embed_model
                            newly_embedded += 1
                            ollama_ok = True
                        else:
                            ollama_failed = True
                            ollama_err = str(err or "Ollama unavailable")
                            self.logger.warning(
                                "RAG Ollama embedding unavailable (%s); continuing with FTS5 index only.",
                                ollama_err,
                            )

                    conn.execute(
                        """
                        INSERT INTO rag_chunks (
                            chunk_id, source_type, source_path, heading_path, title, slug, tags,
                            metadata_json, content, content_hash, embedding_blob, embedding_dim,
                            embedding_model, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cid,
                            ch["source_type"],
                            ch["source_path"],
                            ch["heading_path"],
                            ch["title"],
                            ch["slug"],
                            ch["tags"],
                            json.dumps(ch["metadata"], ensure_ascii=False),
                            ch["content"],
                            c_hash,
                            blob,
                            dim,
                            model_used,
                            ch["updated_at"] or now_iso,
                        ),
                    )
                    conn.execute(
                        "INSERT INTO rag_fts (chunk_id, title, heading_path, tags, content) VALUES (?, ?, ?, ?, ?)",
                        (cid, ch["title"], ch["heading_path"], ch["tags"], ch["content"]),
                    )

                emb_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE embedding_blob IS NOT NULL AND embedding_dim > 0"
                ).fetchone()
                embedded_count = int(emb_row["cnt"]) if emb_row else 0
                mode = "hybrid" if embedded_count > 0 else "fts5_only"
                self._set_meta(conn, "last_indexed_at", now_iso)
                self._set_meta(conn, "mode", mode)
                self._set_meta(conn, "embed_model", self.embed_model)
                self._set_meta(
                    conn,
                    "ollama_status",
                    "ok" if ollama_ok and not ollama_failed else ("degraded" if ollama_failed else "untested"),
                )
                self._set_meta(conn, "ollama_last_error", ollama_err)

        return {
            "chunks_total": len(chunks),
            "embedded_count": embedded_count,
            "newly_embedded": newly_embedded,
            "mode": "hybrid" if embedded_count > 0 else "fts5_only",
            "ollama_status": "degraded" if ollama_failed else ("ok" if ollama_ok else "fts5_only"),
            "ollama_error": ollama_err or None,
            "db_path": str(self.db_path),
        }

    def _fts_search(
        self,
        conn: sqlite3.Connection,
        query: str,
        *,
        limit: int,
        source_types: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        tokens = _build_fts_tokens(query)
        type_clause = ""
        type_params: list[Any] = []
        if source_types:
            placeholders = ", ".join("?" for _ in source_types)
            type_clause = f" AND c.source_type IN ({placeholders})"
            type_params = list(source_types)

        if not tokens:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.source_type, c.source_path, c.heading_path, c.title, c.slug,
                       c.tags, c.metadata_json, c.content, c.updated_at,
                       substr(c.content, 1, 220) AS snippet
                FROM rag_chunks c
                WHERE 1=1 {type_clause}
                ORDER BY c.updated_at DESC, c.chunk_id ASC
                LIMIT ?
                """,
                (*type_params, limit),
            ).fetchall()
            return [dict(r) for r in rows]

        fts_expr = " OR ".join(f'"{tok}"' for tok in tokens[:10])
        try:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.source_type, c.source_path, c.heading_path, c.title, c.slug,
                       c.tags, c.metadata_json, c.content, c.updated_at,
                       bm25(rag_fts) AS fts_bm25,
                       snippet(rag_fts, 4, '[', ']', '...', 18) AS snippet
                FROM rag_fts
                JOIN rag_chunks c ON c.chunk_id = rag_fts.chunk_id
                WHERE rag_fts MATCH ? {type_clause}
                ORDER BY fts_bm25 ASC, c.updated_at DESC
                LIMIT ?
                """,
                (fts_expr, *type_params, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        if not rows:
            like_term = f"%{tokens[0]}%"
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.source_type, c.source_path, c.heading_path, c.title, c.slug,
                       c.tags, c.metadata_json, c.content, c.updated_at,
                       substr(c.content, 1, 220) AS snippet
                FROM rag_chunks c
                WHERE (c.title LIKE ? OR c.heading_path LIKE ? OR c.tags LIKE ? OR c.content LIKE ?) {type_clause}
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (like_term, like_term, like_term, like_term, *type_params, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def _semantic_search(
        self,
        conn: sqlite3.Connection,
        query_vec: list[float],
        *,
        limit: int,
        source_types: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        type_clause = ""
        params: list[Any] = [len(query_vec)]
        if source_types:
            placeholders = ", ".join("?" for _ in source_types)
            type_clause = f" AND source_type IN ({placeholders})"
            params.extend(source_types)

        rows = conn.execute(
            f"""
            SELECT chunk_id, source_type, source_path, heading_path, title, slug, tags,
                   metadata_json, content, updated_at, embedding_blob
            FROM rag_chunks
            WHERE embedding_blob IS NOT NULL AND embedding_dim = ? {type_clause}
            """,
            tuple(params),
        ).fetchall()

        scored: list[dict[str, Any]] = []
        for r in rows:
            vec = _unpack_vector(r["embedding_blob"])
            sim = cosine_similarity(query_vec, vec)
            if sim <= 0.0:
                continue
            item = {k: r[k] for k in r.keys() if k != "embedding_blob"}
            item["snippet"] = item["content"][:220]
            item["semantic_score"] = round(float(sim), 6)
            scored.append(item)
        scored.sort(key=lambda it: (-float(it["semantic_score"]), str(it["chunk_id"])))
        return scored[:limit]

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        source_types: tuple[str, ...] | None = None,
        embed_fn: Callable[[str], list[float] | None] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        allow_ollama: bool = True,
        log_retrieval: bool = True,
        logger: logging.Logger | None = None,
    ) -> list[dict[str, Any]]:
        """Run hybrid FTS5 + Ollama vector search fused via RRF, degrading cleanly to FTS5."""
        max_hits = max(1, int(limit or self.default_top_k))
        candidate_k = max(max_hits * 3, 15)
        log = logger or self.logger

        with closing(self._connect()) as conn:
            fts_hits = self._fts_search(conn, query, limit=candidate_k, source_types=source_types)
            emb_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE embedding_blob IS NOT NULL AND embedding_dim > 0"
            ).fetchone()
            has_embeddings = bool(emb_cnt_row and int(emb_cnt_row["cnt"]) > 0)

            semantic_hits: list[dict[str, Any]] = []
            mode = "fts5_only"
            clean_query = str(query or "").strip()

            if allow_ollama and has_embeddings and clean_query:
                q_vec: list[float] | None = None
                err: str | None = None
                if embed_fn is not None:
                    try:
                        q_vec = embed_fn(clean_query)
                    except Exception as exc:
                        err = redact_text(str(exc))
                else:
                    q_vec, err = embed_text_ollama(
                        clean_query,
                        base_url=self.ollama_url,
                        model=self.embed_model,
                        timeout=self.timeout_seconds,
                        urlopen_fn=urlopen_fn,
                    )
                if q_vec:
                    semantic_hits = self._semantic_search(
                        conn,
                        q_vec,
                        limit=candidate_k,
                        source_types=source_types,
                    )
                    if semantic_hits:
                        mode = "hybrid"
                elif err:
                    log.warning("RAG query embedding unavailable (%s); falling back to FTS5 only.", err)

        fused = rrf_fuse(fts_hits, semantic_hits, k=self.rrf_k, limit=max_hits)
        for item in fused:
            item["retrieval_mode"] = mode
            try:
                item["metadata"] = json.loads(item.pop("metadata_json", "{}") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}

        if log_retrieval:
            chunk_refs = [
                redact_text(f"{h['chunk_id']}({h['source_type']}:{h['heading_path']})", preserve_home=True)
                for h in fused
            ]
            msg = "RAG retrieval mode=%s query=%r hits=%d chunks=[%s]"
            args = (
                mode,
                redact_text(clean_query)[:120],
                len(fused),
                ", ".join(chunk_refs),
            )
            log.info(msg, *args)
            if log is not self.logger:
                self.logger.info(msg, *args)
        return fused

    def get_stats(self) -> dict[str, Any]:
        """Return non-network summary of rag.sqlite chunk counts, mode, and consolidation state."""
        return get_rag_status(self.cfg)


def get_rag_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only RAG status snapshot without opening network connections or building empty files."""
    config = cfg or load_config()
    db_path = resolve_rag_db_path(config)
    rag_cfg = _rag_cfg(config)
    if not db_path.is_file():
        return {
            "exists": False,
            "db_path": str(db_path),
            "chunks_total": 0,
            "embedded_chunks": 0,
            "mode": "fts5_only",
            "embed_model": str(rag_cfg.get("embed_model") or DEFAULT_EMBED_MODEL),
            "last_indexed_at": None,
            "last_consolidation_at": None,
            "ollama_status": "not_indexed",
        }
    try:
        with closing(sqlite3.connect(str(db_path), timeout=2.0)) as conn:
            conn.row_factory = sqlite3.Row
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM rag_chunks").fetchone()
            emb_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE embedding_blob IS NOT NULL AND embedding_dim > 0"
            ).fetchone()
            meta_rows = conn.execute("SELECT key, value FROM rag_meta").fetchall()
            meta = {str(r["key"]): str(r["value"]) for r in meta_rows}
            total = int(total_row["cnt"]) if total_row else 0
            embedded = int(emb_row["cnt"]) if emb_row else 0
            mode = "hybrid" if embedded > 0 else "fts5_only"
            return {
                "exists": True,
                "db_path": str(db_path),
                "chunks_total": total,
                "embedded_chunks": embedded,
                "mode": meta.get("mode") if embedded > 0 else mode,
                "embed_model": meta.get("embed_model") or str(rag_cfg.get("embed_model") or DEFAULT_EMBED_MODEL),
                "last_indexed_at": meta.get("last_indexed_at") or None,
                "last_consolidation_at": meta.get("last_consolidation_at") or None,
                "ollama_status": meta.get("ollama_status") or ("ok" if embedded > 0 else "fts5_only"),
            }
    except (sqlite3.Error, OSError):
        return {
            "exists": True,
            "db_path": str(db_path),
            "chunks_total": 0,
            "embedded_chunks": 0,
            "mode": "fts5_only",
            "embed_model": str(rag_cfg.get("embed_model") or DEFAULT_EMBED_MODEL),
            "last_indexed_at": None,
            "last_consolidation_at": None,
            "ollama_status": "error",
        }


def format_rag_status_line(rag_status: dict[str, Any] | None) -> str:
    """Format compact single-line RAG status for ./jarvis-status."""
    st = rag_status or {}
    chunks = int(st.get("chunks_total", 0))
    embedded = int(st.get("embedded_chunks", 0))
    mode_label = "hybrid" if str(st.get("mode") or "") == "hybrid" else "fts5-fallback"
    cons = str(st.get("last_consolidation_at") or "never")
    if not st.get("exists"):
        return f"RAG memory: 0 chunks | mode={mode_label} (not indexed) | consolidated={cons}"
    return f"RAG memory: {chunks} chunks ({embedded} embedded) | mode={mode_label} | consolidated={cons}"


def _canonical_record_hash(kind: str, obj: Any) -> str:
    raw = json.dumps({"kind": kind, "data": obj}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _collect_unconsolidated_entries(
    cfg: dict[str, Any],
    *,
    seen_hashes: set[str],
    max_records: int,
) -> tuple[
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, str]],
    list[str],
]:
    memory_dir = get_path(cfg, "memory_dir")
    data_dir = get_path(cfg, "data_dir")
    logs_dir = get_path(cfg, "logs_dir")
    scan_limit = max(20, max_records * 4)

    facts: list[tuple[str, dict[str, Any]]] = []
    seen_fact_files: set[Path] = set()
    for cand in (memory_dir / "facts.jsonl", data_dir / "facts.jsonl"):
        rp = cand.resolve()
        if rp in seen_fact_files or not cand.is_file():
            continue
        seen_fact_files.add(rp)
        for row in _read_jsonl_tail(cand, max_lines=scan_limit):
            slug = str(row.get("slug") or "")
            source = str(row.get("source") or "")
            if slug.startswith("consolidation-") or "jarvis.rag:consolidat" in source:
                continue
            h = _canonical_record_hash("fact", row)
            if h in seen_hashes:
                continue
            facts.append((h, row))

    actions: list[tuple[str, dict[str, Any]]] = []
    seen_action_files: set[Path] = set()
    for cand in (logs_dir / "actions.jsonl", data_dir / "actions.jsonl"):
        rp = cand.resolve()
        if rp in seen_action_files or not cand.is_file():
            continue
        seen_action_files.add(rp)
        for row in _read_jsonl_tail(cand, max_lines=scan_limit):
            act = str(row.get("action") or "")
            if act in ("memory_consolidation",):
                continue
            h = _canonical_record_hash("action", row)
            if h in seen_hashes:
                continue
            actions.append((h, row))

    log_entries: list[tuple[str, str]] = []
    log_md = memory_dir / "log.md"
    if log_md.is_file():
        tail_lines: deque[str] = deque(maxlen=scan_limit)
        with log_md.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip().startswith("## [") and "consolidat" not in line.lower():
                    tail_lines.append(redact_text(line.strip(), preserve_home=True))
        for entry in tail_lines:
            h = _canonical_record_hash("log", entry)
            if h in seen_hashes:
                continue
            log_entries.append((h, entry))

    selected_facts = facts[-max_records:]
    selected_actions = actions[-max_records:]
    selected_logs = log_entries[-max_records:]
    overflow_hashes = (
        [h for h, _ in facts[:-max_records]]
        + [h for h, _ in actions[:-max_records]]
        + [h for h, _ in log_entries[:-max_records]]
    )
    return selected_facts, selected_actions, selected_logs, overflow_hashes


def _build_deterministic_consolidation_markdown(
    date_str: str,
    facts: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    log_entries: list[str],
) -> str:
    lines = [
        f"Nightly memory consolidation run for {date_str} (deterministic offline summary).",
        "",
        "## Overview",
        f"- New facts recorded: {len(facts)}",
        f"- New action audit records: {len(actions)}",
        f"- New memory log entries: {len(log_entries)}",
    ]

    if facts:
        lines.extend(["", "## Consolidated Facts"])
        for row in facts:
            title = redact_text(str(row.get("title") or row.get("slug") or "fact"), preserve_home=True)
            summary = redact_text(str(row.get("summary") or ""), preserve_home=True)
            vol = str(row.get("volatility") or "unknown")
            lines.append(f"- **{title}** (`{vol}`): {summary}")

    if actions:
        counts: dict[tuple[str, str], int] = {}
        notable: list[str] = []
        for row in actions:
            act = str(row.get("action") or "unknown")
            st = str(row.get("status") or "unknown")
            counts[(act, st)] = counts.get((act, st), 0) + 1
            if st not in ("ok", "completed") and len(notable) < 8:
                detail = redact_text(json.dumps(row.get("detail") or {}, ensure_ascii=False), preserve_home=True)[:160]
                notable.append(f"- `{act}` ({st}): {detail}")
        lines.extend(["", "## Action Audit Summary"])
        for (act, st), cnt in sorted(counts.items()):
            lines.append(f"- `{act}` [{st}]: {cnt}")
        if notable:
            lines.extend(["", "### Non-OK / Notable Events", *notable])

    if log_entries:
        lines.extend(["", "## Recent Wiki Log Highlights"])
        for entry in log_entries[-10:]:
            lines.append(f"- {entry.lstrip('# ').strip()}")

    return "\n".join(lines).strip()


def consolidate_memory(
    cfg: dict[str, Any] | None = None,
    *,
    max_records: int | None = None,
    brain: Any = None,
    use_llm: bool = True,
    embed: bool = False,
    now_dt: datetime | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Bounded consolidation of unconsolidated facts, actions, and wiki log entries into wiki/."""
    from jarvis.memory import MemoryStore

    config = cfg or load_config()
    ensure_runtime_dirs(config)
    log = logger or _rag_logger(config)
    rag_cfg = _rag_cfg(config)
    cap = max(
        1,
        min(
            200,
            int(max_records if max_records is not None else rag_cfg.get("consolidation_max_records", DEFAULT_CONSOLIDATION_MAX_RECORDS)),
        ),
    )

    now = now_dt or datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    now_iso = now.isoformat(timespec="seconds")

    idx = RagIndex(config, logger=log)
    with closing(idx._connect()) as conn:
        raw_seen = idx._get_meta(conn, "consolidated_hashes_json", "[]")
        try:
            seen_list = [str(x) for x in json.loads(raw_seen) if x]
        except json.JSONDecodeError:
            seen_list = []
    seen_hashes = set(seen_list)

    fact_pairs, action_pairs, log_pairs, overflow_hashes = _collect_unconsolidated_entries(
        config,
        seen_hashes=seen_hashes,
        max_records=cap,
    )
    if not fact_pairs and not action_pairs and not log_pairs:
        return {
            "consolidated": False,
            "reason": "no_new_records",
            "date": date_str,
            "facts_count": 0,
            "actions_count": 0,
            "log_entries_count": 0,
            "note_path": None,
        }

    facts = [r for _, r in fact_pairs]
    actions = [r for _, r in action_pairs]
    logs_txt = [t for _, t in log_pairs]
    deterministic_md = _build_deterministic_consolidation_markdown(date_str, facts, actions, logs_txt)

    summary_mode = "deterministic_fallback"
    final_body = deterministic_md

    if use_llm:
        client = brain
        if client is None:
            try:
                from jarvis.brain import GroqBrain, get_provider_health_summary

                health = get_provider_health_summary(config, now_epoch=now.timestamp())
                all_unavailable = all(
                    bool((health.get(p) or {}).get("cooling_down") or (health.get(p) or {}).get("cap_reached"))
                    for p in ("gemini", "groq")
                )
                if not all_unavailable:
                    client = GroqBrain(config, logger=log)
            except Exception:
                client = None
        if client is not None:
            try:
                prompt_text = redact_text(deterministic_md, preserve_home=True)[:2800]
                res = client.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Summarize Jarvis memory events concisely into 3-5 markdown bullet points "
                                "(key learnings, completed work, failures/risks). Never include secrets or tokens."
                            ),
                        },
                        {"role": "user", "content": prompt_text},
                    ],
                    json_mode=False,
                    max_tokens=360,
                )
                if getattr(res, "ok", False) and str(getattr(res, "content", "")).strip():
                    llm_bullets = redact_text(str(res.content).strip(), preserve_home=True)
                    prov = str(getattr(res, "provider", "") or "llm")
                    mod = str(getattr(res, "model", "") or "unknown")
                    summary_mode = f"llm:{prov}:{mod}"
                    final_body = f"## Synthesis ({prov}:{mod})\n\n{llm_bullets}\n\n{deterministic_md}"
            except Exception as exc:
                log.warning("Consolidation LLM summary unavailable (%s); using deterministic summary.", redact_text(str(exc)))

    store = MemoryStore(config)
    slug = f"consolidation-{date_str}"
    title_str = f"Memory Consolidation {date_str}"
    existing_note = store.wiki_dir / f"{slug}.md"
    if existing_note.is_file():
        _, prev_body = _parse_frontmatter(existing_note.read_text(encoding="utf-8", errors="replace"))
        prev_lines = prev_body.strip().splitlines()
        if prev_lines and prev_lines[0].strip() == f"# {title_str}":
            prev_lines = prev_lines[1:]
        prev_clean = "\n".join(prev_lines).strip()
        if prev_clean:
            final_body = f"{prev_clean}\n\n---\n\n### Pass at {now_iso}\n\n{final_body}"

    saved = store.remember(
        title=title_str,
        content=final_body,
        tags=["consolidation", "nightly", "memory"],
        category="Learnings",
        source="jarvis.rag:consolidate",
        volatility="slow",
        slug=slug,
        log_action=False,
    )

    new_hashes = [h for h, _ in fact_pairs] + [h for h, _ in action_pairs] + [h for h, _ in log_pairs] + overflow_hashes
    updated_seen = (seen_list + [h for h in new_hashes if h not in seen_hashes])[-600:]

    idx.index(embed=embed)
    with closing(idx._connect()) as conn:
        with conn:
            idx._set_meta(conn, "last_consolidation_at", now_iso)
            idx._set_meta(conn, "consolidated_hashes_json", json.dumps(updated_seen))

    log.info(
        "Consolidated memory %s: facts=%d actions=%d logs=%d mode=%s note=%s",
        date_str,
        len(facts),
        len(actions),
        len(logs_txt),
        summary_mode,
        redact_text(str(saved["path"]), preserve_home=True),
    )
    return {
        "consolidated": True,
        "date": date_str,
        "note_path": str(saved["path"]),
        "slug": saved["slug"],
        "facts_count": len(facts),
        "actions_count": len(actions),
        "log_entries_count": len(logs_txt),
        "summary_mode": summary_mode,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Hybrid SQLite RAG Memory Index")
    parser.add_argument("--index", action="store_true", help="Rebuild/update RAG index chunks and Ollama embeddings")
    parser.add_argument("--no-embed", action="store_true", help="Skip Ollama embedding step (FTS5 index only)")
    parser.add_argument("--consolidate", action="store_true", help="Consolidate recent facts/actions into a dated wiki note")
    parser.add_argument("--search", type=str, help="Query the hybrid RAG index")
    parser.add_argument("--limit", type=int, default=5, help="Max search hits")
    parser.add_argument("--stats", action="store_true", help="Show RAG index stats")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.consolidate:
        print(json.dumps(consolidate_memory(cfg, embed=not args.no_embed), indent=2))
        return 0
    idx = RagIndex(cfg)
    if args.index:
        print(json.dumps(idx.index(embed=not args.no_embed), indent=2))
        return 0
    if args.search is not None:
        print(json.dumps(idx.search(args.search, limit=args.limit), indent=2))
        return 0
    print(json.dumps(idx.get_stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

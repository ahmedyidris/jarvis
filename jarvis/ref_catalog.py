"""Stdlib-only index and search catalog for docs/reference markdown notes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from jarvis.config import DEFAULT_HOME, PACKAGE_DIR, get_path
from jarvis.safety import redact_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _within_dir(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def resolve_reference_dir(
    *,
    cfg: dict[str, Any] | None = None,
    root_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
) -> Path:
    """Resolve the docs/reference directory portably across OSes and install layouts."""
    if docs_dir is not None:
        return Path(os.path.expanduser(str(docs_dir))).resolve(strict=False)

    if root_dir is not None:
        base = Path(os.path.expanduser(str(root_dir))).resolve(strict=False)
        return (base / "docs" / "reference").resolve(strict=False)

    if isinstance(cfg, dict):
        cfg_home = get_path(cfg, "jarvis_home")
        return (cfg_home / "docs" / "reference").resolve(strict=False)

    env_raw = (os.environ.get("JARVIS_HOME") or os.environ.get("JARVIS_ROOT") or "").strip()
    if env_raw:
        env_home = Path(os.path.expanduser(env_raw)).resolve(strict=False)
        return (env_home / "docs" / "reference").resolve(strict=False)

    candidates = [
        (DEFAULT_HOME / "docs" / "reference").resolve(strict=False),
        (Path.cwd().resolve(strict=False) / "docs" / "reference").resolve(strict=False),
        (PACKAGE_DIR / "docs" / "reference").resolve(strict=False),
        (Path(sys.prefix) / "share" / "jarvis" / "docs" / "reference").resolve(strict=False),
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def _extract_summary(lines: list[str]) -> str:
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "|", "---", "```")):
            continue
        return redact_text(stripped[:200], preserve_home=True)
    return ""


def parse_reference_doc(
    path: Path,
    *,
    ref_dir: Path | None = None,
    include_content: bool = False,
) -> dict[str, Any]:
    """Read and parse non-secret metadata (and optional content) for one markdown file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    headings: list[str] = []
    title = path.stem.replace("_", " ").title()
    found_h1 = False
    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if not match:
            continue
        level = len(match.group(1))
        heading_text = match.group(2).strip()
        headings.append(heading_text)
        if level == 1 and not found_h1:
            title = heading_text
            found_h1 = True

    rel_path = path.name
    if ref_dir is not None and _within_dir(path, ref_dir):
        rel_path = path.resolve(strict=False).relative_to(ref_dir.resolve(strict=False)).as_posix()

    raw_bytes = text.encode("utf-8")
    record: dict[str, Any] = {
        "id": path.stem,
        "filename": path.name,
        "rel_path": rel_path,
        "title": redact_text(title, preserve_home=True),
        "headings": [redact_text(h, preserve_home=True) for h in headings],
        "summary": _extract_summary(lines),
        "line_count": len(lines),
        "byte_size": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    if include_content:
        record["content"] = text
    return record


def _iter_markdown_files(ref_dir: Path) -> list[Path]:
    if not ref_dir.is_dir():
        return []
    files: list[Path] = []
    for candidate in sorted(ref_dir.glob("*.md"), key=lambda p: p.name.lower()):
        if candidate.name.startswith(".") or not candidate.is_file():
            continue
        if not _within_dir(candidate, ref_dir):
            continue
        files.append(candidate)
    return files


def list_reference_docs(
    *,
    cfg: dict[str, Any] | None = None,
    root_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Index all markdown documents inside the resolved docs/reference directory."""
    ref_dir = resolve_reference_dir(cfg=cfg, root_dir=root_dir, docs_dir=docs_dir)
    return [parse_reference_doc(path, ref_dir=ref_dir, include_content=False) for path in _iter_markdown_files(ref_dir)]


def load_reference_doc(
    identifier: str,
    *,
    cfg: dict[str, Any] | None = None,
    root_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load one reference markdown document by stem or filename safely."""
    raw = str(identifier or "").strip()
    if not raw or raw.startswith(".") or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid reference document identifier: {identifier!r}")

    ref_dir = resolve_reference_dir(cfg=cfg, root_dir=root_dir, docs_dir=docs_dir)
    wanted_names = {raw, raw if raw.endswith(".md") else f"{raw}.md"}
    wanted_lower = {name.lower() for name in wanted_names}

    for path in _iter_markdown_files(ref_dir):
        if path.name in wanted_names or path.stem == raw or path.name.lower() in wanted_lower:
            return parse_reference_doc(path, ref_dir=ref_dir, include_content=True)

    raise FileNotFoundError(f"Reference document not found: {raw}")


def _tokenize_query(query: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in _TOKEN_RE.findall(str(query or "").lower()):
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def search_reference_docs(
    query: str,
    *,
    cfg: dict[str, Any] | None = None,
    root_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
    limit: int = 10,
    max_snippets: int = 3,
) -> list[dict[str, Any]]:
    """Search docs/reference notes offline using token & phrase scoring."""
    q_norm = re.sub(r"\s+", " ", str(query or "").strip().lower())
    if not q_norm:
        return []
    tokens = _tokenize_query(q_norm)
    if not tokens:
        return []

    ref_dir = resolve_reference_dir(cfg=cfg, root_dir=root_dir, docs_dir=docs_dir)
    hits: list[dict[str, Any]] = []
    max_results = max(1, int(limit))
    snippet_cap = max(0, int(max_snippets))

    for path in _iter_markdown_files(ref_dir):
        doc = parse_reference_doc(path, ref_dir=ref_dir, include_content=True)
        content = str(doc.pop("content", ""))
        title_lower = doc["title"].lower()
        headings_lower = [h.lower() for h in doc["headings"]]
        content_lower = content.lower()

        matched_tokens = [tok for tok in tokens if tok in title_lower or tok in content_lower]
        if not matched_tokens:
            continue

        title_hits = sum(title_lower.count(tok) for tok in matched_tokens)
        heading_hits = sum(h.count(tok) for h in headings_lower for tok in matched_tokens)
        body_hits = sum(content_lower.count(tok) for tok in matched_tokens)

        phrase_bonus = 0
        if q_norm in title_lower:
            phrase_bonus += 12
        elif any(q_norm in h for h in headings_lower):
            phrase_bonus += 8
        elif q_norm in content_lower:
            phrase_bonus += 6

        score = (len(matched_tokens) * 10) + (title_hits * 5) + (heading_hits * 3) + min(body_hits, 10) + phrase_bonus
        matched_headings = [
            h for h, hl in zip(doc["headings"], headings_lower) if any(tok in hl for tok in matched_tokens)
        ][:5]

        snippets: list[dict[str, Any]] = []
        if snippet_cap > 0:
            for idx, line in enumerate(content.splitlines(), start=1):
                line_low = line.lower()
                if any(tok in line_low for tok in matched_tokens):
                    snippets.append(
                        {
                            "line": idx,
                            "text": redact_text(line.strip()[:180], preserve_home=True),
                        }
                    )
                    if len(snippets) >= snippet_cap:
                        break

        hit = dict(doc)
        hit["score"] = score
        hit["matched_tokens"] = matched_tokens
        hit["matched_headings"] = matched_headings
        hit["snippets"] = snippets
        hits.append(hit)

    hits.sort(key=lambda item: (-int(item["score"]), -len(item["matched_tokens"]), str(item["id"])))
    return hits[:max_results]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Browse and search Jarvis docs/reference markdown notes.")
    parser.add_argument("--docs-dir", default=None, help="Explicit path to reference markdown directory.")
    parser.add_argument("--root-dir", default=None, help="Workspace root containing docs/reference.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("list", help="List indexed reference docs.")

    p_show = sub.add_parser("show", help="Show a reference doc by id or filename.")
    p_show.add_argument("name", help="Document stem or filename.")

    p_search = sub.add_parser("search", help="Search reference docs.")
    p_search.add_argument("query", nargs="+", help="Search terms.")
    p_search.add_argument("--limit", type=int, default=10, help="Maximum matching documents.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = args.cmd or "list"

    if cmd == "show":
        try:
            doc = load_reference_doc(args.name, root_dir=args.root_dir, docs_dir=args.docs_dir)
        except (ValueError, FileNotFoundError) as exc:
            if args.json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(str(exc), file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(doc, indent=2, ensure_ascii=False))
        else:
            print(doc["content"])
        return 0

    if cmd == "search":
        q = " ".join(args.query)
        hits = search_reference_docs(q, root_dir=args.root_dir, docs_dir=args.docs_dir, limit=args.limit)
        if args.json:
            print(json.dumps(hits, indent=2, ensure_ascii=False))
        else:
            for item in hits:
                print(f"- {item['id']} (score={item['score']}): {item['title']}")
        return 0

    docs = list_reference_docs(root_dir=args.root_dir, docs_dir=args.docs_dir)
    if args.json:
        print(json.dumps(docs, indent=2, ensure_ascii=False))
    else:
        for item in docs:
            print(f"- {item['id']}: {item['title']} ({item['line_count']} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

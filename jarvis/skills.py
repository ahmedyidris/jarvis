"""On-demand skill catalog and SKILL.md loader for Jarvis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from jarvis.config import get_path, load_config

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.DOTALL)


def resolve_skills_dir(
    skills_dir: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve the skills directory inside jarvis_home (or an explicit override)."""
    if skills_dir is not None:
        return Path(skills_dir).expanduser()
    config = cfg or load_config()
    return get_path(config, "jarvis_home") / "skills"


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight YAML frontmatter from a SKILL.md document."""
    match = _FRONTMATTER_RE.match(text or "")
    if not match:
        return {}, text or ""

    raw_block = match.group(1)
    body = (text or "")[match.end() :]
    meta: dict[str, Any] = {}
    current_key: str | None = None
    nested_key: str | None = None

    for line in raw_block.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] in (" ", "\t") and current_key is not None:
            stripped = line.strip()
            if nested_key == current_key and isinstance(meta.get(current_key), dict) and ":" in stripped:
                sub_k, sub_v = stripped.split(":", 1)
                meta[current_key][sub_k.strip()] = sub_v.strip().strip("\"'")
            elif isinstance(meta.get(current_key), str):
                prev = meta[current_key]
                meta[current_key] = f"{prev} {stripped}".strip()
            continue

        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        current_key = key
        if not val:
            meta[key] = {}
            nested_key = key
        else:
            nested_key = None
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            meta[key] = val

    return meta, body


def list_skills(
    skills_dir: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """List available skills with name and description parsed from each SKILL.md."""
    root = resolve_skills_dir(skills_dir, cfg=cfg)
    if not root.is_dir():
        return []

    skills: list[dict[str, str]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        skill_file = entry / "SKILL.md"
        if not skill_file.is_file():
            continue
        raw = skill_file.read_text(encoding="utf-8", errors="replace")
        meta, _ = parse_frontmatter(raw)
        name = str(meta.get("name") or entry.name).strip()
        description = str(meta.get("description") or "").strip()
        skills.append(
            {
                "name": name,
                "description": description,
                "dir_name": entry.name,
                "path": str(skill_file),
            }
        )
    return skills


def get_skill(
    name: str,
    skills_dir: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return full metadata and raw SKILL.md text for a skill by name or folder name."""
    target = (name or "").strip()
    if not target:
        raise ValueError("Skill name must not be empty")

    root = resolve_skills_dir(skills_dir, cfg=cfg)
    catalog = list_skills(root, cfg=cfg)
    target_lower = target.lower()

    chosen: dict[str, str] | None = None
    for item in catalog:
        if item["name"] == target or item["dir_name"] == target:
            chosen = item
            break
    if chosen is None:
        for item in catalog:
            if item["name"].lower() == target_lower or item["dir_name"].lower() == target_lower:
                chosen = item
                break
    if chosen is None:
        raise FileNotFoundError(f"Skill '{target}' not found under {root}")

    raw_text = Path(chosen["path"]).read_text(encoding="utf-8", errors="replace")
    meta, body = parse_frontmatter(raw_text)
    return {
        "name": chosen["name"],
        "description": chosen["description"],
        "dir_name": chosen["dir_name"],
        "path": chosen["path"],
        "frontmatter": meta,
        "body": body,
        "text": raw_text,
    }


def load_skill(
    name: str,
    skills_dir: Path | str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Load and return a single skill's SKILL.md text on demand."""
    return str(get_skill(name, skills_dir, cfg=cfg)["text"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List and inspect ported Jarvis skills")
    parser.add_argument("--list", action="store_true", help="List available skills and descriptions")
    parser.add_argument("--load", type=str, help="Print full SKILL.md text for a named skill")
    args = parser.parse_args(argv)

    if args.load:
        try:
            print(load_skill(args.load))
            return 0
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1

    print(json.dumps(list_skills(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

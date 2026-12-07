"""Centralized configuration and logging helpers for Jarvis."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_HOME = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH = DEFAULT_HOME / "config.json"
_LEGACY_DEV_HOME = "/home/ahmedyidris/jarvis"


def get_user_home() -> Path:
    """Return Path.home() with safe fallback if home env vars are cleared on Windows."""
    try:
        return Path.home()
    except RuntimeError:
        raw = (
            os.environ.get("HOME")
            or os.environ.get("USERPROFILE")
            or os.environ.get("JARVIS_HOME")
            or os.environ.get("JARVIS_ROOT")
            or ""
        ).strip()
        if raw:
            return Path(raw)
        return DEFAULT_HOME


_safe_home = get_user_home


def _expand(path_str: str, base_dir: Path) -> Path:
    text = str(path_str)
    if text == "~":
        return _safe_home().resolve()
    if text.startswith(("~/", "~\\")):
        return (_safe_home() / text[2:]).resolve()
    expanded = Path(os.path.expanduser(text))
    if expanded.is_absolute():
        return expanded
    return (base_dir / expanded).resolve()


def _env_workspace_root() -> Path | None:
    """Return configured JARVIS_HOME or JARVIS_ROOT override, if set."""
    raw = (os.environ.get("JARVIS_HOME") or os.environ.get("JARVIS_ROOT") or "").strip()
    if not raw:
        return None
    return Path(os.path.expanduser(raw)).resolve()


def _resolve_jarvis_home(
    paths: dict[str, Any],
    base_home: Path,
    *,
    allow_env: bool = True,
) -> Path:
    """Resolve jarvis_home portably against workspace/repo root instead of a fixed user dir."""
    raw_home = str(paths.get("jarvis_home") or "").strip()
    env_home = _env_workspace_root() if allow_env else None
    if not raw_home or raw_home == ".":
        return env_home if env_home is not None else base_home.resolve()
    if raw_home.rstrip("/\\") == _LEGACY_DEV_HOME:
        legacy_path = Path(raw_home)
        if legacy_path.exists():
            return legacy_path.resolve()
        return env_home if env_home is not None else base_home.resolve()
    return _expand(raw_home, base_home)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.json and resolve configured directory paths."""
    env_cfg = os.environ.get("JARVIS_CONFIG", "").strip()
    selected = config_path or env_cfg or None
    env_home = _env_workspace_root()
    if selected is not None:
        cfg_file = Path(selected).expanduser().resolve()
        with cfg_file.open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = json.load(fh)
        default_jarvis_home = cfg_file.parent
        allow_env_home = False
    else:
        candidates: list[Path] = []
        if env_home is not None:
            candidates.append(env_home / "config.json")
        candidates.extend(
            [
                DEFAULT_CONFIG_PATH,
                Path.cwd() / "config.json",
                _safe_home() / ".config" / "jarvis" / "config.json",
            ]
        )
        found = next((p.resolve() for p in candidates if p.is_file()), None)
        if found is not None:
            cfg_file = found
            with cfg_file.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            default_jarvis_home = env_home if env_home is not None else cfg_file.parent
        else:
            cfg_file = Path.cwd() / "config.json"
            cfg = {}
            default_jarvis_home = env_home if env_home is not None else Path.cwd().resolve()
        allow_env_home = True

    paths = cfg.setdefault("paths", {})
    jarvis_home = _resolve_jarvis_home(paths, default_jarvis_home, allow_env=allow_env_home)
    paths["jarvis_home"] = str(jarvis_home)

    resolved_paths = {
        "jarvis_home": jarvis_home,
        "clips_root": _expand(paths.get("clips_root", "~/jarvis-clips"), jarvis_home),
        "clips_inbox": _expand(paths.get("clips_inbox", "~/jarvis-clips/inbox"), jarvis_home),
        "clips_drafts": _expand(paths.get("clips_drafts", "~/jarvis-clips/drafts"), jarvis_home),
        "clips_done": _expand(paths.get("clips_done", "~/jarvis-clips/done"), jarvis_home),
        "logs_dir": _expand(paths.get("logs_dir", "logs"), jarvis_home),
        "data_dir": _expand(paths.get("data_dir", "data"), jarvis_home),
        "approvals_pending_dir": _expand(paths.get("approvals_pending_dir", "approvals/pending"), jarvis_home),
        "approvals_approved_dir": _expand(paths.get("approvals_approved_dir", "approvals/approved"), jarvis_home),
        "memory_dir": _expand(paths.get("memory_dir", "data/memory"), jarvis_home),
        "stop_file": _expand(paths.get("stop_file", "STOP"), jarvis_home),
        "env_file": _expand(paths.get("env_file", "~/.config/jarvis/.env"), jarvis_home),
    }
    cfg["_resolved_paths"] = resolved_paths
    cfg["_config_path"] = cfg_file
    return cfg


def get_path(cfg: dict[str, Any], key: str) -> Path:
    """Return a resolved Path for a configured path key."""
    resolved = cfg.get("_resolved_paths")
    if isinstance(resolved, dict) and key in resolved:
        return resolved[key]
    paths = cfg.get("paths", {})
    base_home = DEFAULT_HOME if (DEFAULT_CONFIG_PATH.is_file() or (DEFAULT_HOME / "jarvis").is_dir()) else Path.cwd().resolve()
    jarvis_home = _resolve_jarvis_home(paths, base_home, allow_env=True)
    defaults = {
        "clips_root": "~/jarvis-clips",
        "clips_inbox": "~/jarvis-clips/inbox",
        "clips_drafts": "~/jarvis-clips/drafts",
        "clips_done": "~/jarvis-clips/done",
        "logs_dir": "logs",
        "data_dir": "data",
        "approvals_pending_dir": "approvals/pending",
        "approvals_approved_dir": "approvals/approved",
        "memory_dir": "data/memory",
        "stop_file": "STOP",
        "env_file": "~/.config/jarvis/.env",
    }
    raw = cfg.get("paths", {}).get(key, defaults.get(key))
    if raw is None:
        raise KeyError(key)
    return _expand(raw, jarvis_home)


def ensure_runtime_dirs(cfg: dict[str, Any], *, include_clips: bool = False) -> None:
    """Create non-secret runtime directories under Jarvis home if missing."""
    keys = [
        "logs_dir",
        "data_dir",
        "approvals_pending_dir",
        "approvals_approved_dir",
        "memory_dir",
    ]
    if include_clips:
        keys.extend(["clips_inbox", "clips_drafts"])
    for key in keys:
        get_path(cfg, key).mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_file: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure a file + console logger without duplicating handlers."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger

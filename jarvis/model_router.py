"""Hardware-adaptive local/cloud LLM router for Jarvis (stdlib only)."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from jarvis.brain import get_provider_health_summary
from jarvis.config import load_config
from jarvis.diagnostics import _read_memory_info
from jarvis.providers.gemini import GEMINI_MODEL, load_cached_gemini_model
from jarvis.safety import sanitize_record

DEFAULT_MIN_LOCAL_RAM_MB = 1800
DEFAULT_MEDIUM_LOCAL_RAM_MB = 4096
DEFAULT_OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_OLLAMA_TIMEOUT_S = 1.5

DEFAULT_TASK_PREFERENCES: dict[str, tuple[str, ...]] = {
    "code": ("qwen2.5-coder", "codellama", "deepseek-coder", "starcoder", "codegemma"),
    "embed": ("nomic-embed-text", "mxbai-embed-large", "all-minilm", "bge-m3"),
    "summarize": ("llama3.2", "llama3.1", "qwen2.5", "phi3", "gemma2", "mistral"),
    "chat": ("llama3.2", "qwen2.5", "gemma2", "phi3", "mistral", "llama3.1"),
}

_EMBED_MARKERS = ("embed", "nomic-embed", "mxbai-embed", "minilm", "bge-")
_CODE_MARKERS = ("coder", "codellama", "starcoder", "codegemma", "codestral")
_PARAM_SIZE_RE = re.compile(r"[:_-](\d+(?:\.\d+)?)b\b", re.IGNORECASE)
_SUPPORTED_TASKS = ("chat", "code", "summarize", "embed")


def _router_cfg(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    raw = config.get("model_router")
    return dict(raw) if isinstance(raw, dict) else {}


def _tags_url_from_cfg(cfg: dict[str, Any]) -> str:
    rcfg = _router_cfg(cfg)
    explicit = str(rcfg.get("ollama_tags_url") or "").strip()
    if explicit:
        return explicit
    rag_url = str(((cfg.get("memory") or {}).get("rag") or {}).get("ollama_url") or "").strip()
    if rag_url:
        base = rag_url.split("/api/", 1)[0].rstrip("/")
        if base:
            return f"{base}/api/tags"
    return DEFAULT_OLLAMA_TAGS_URL


def probe_ollama_models(
    cfg: dict[str, Any] | None = None,
    *,
    timeout: float | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> tuple[bool, list[str]]:
    """Query local Ollama /api/tags with a short timeout; returns (reachable, model_names)."""
    config = cfg or load_config()
    rcfg = _router_cfg(config)
    url = _tags_url_from_cfg(config)
    req_timeout = float(timeout if timeout is not None else rcfg.get("ollama_timeout_seconds", DEFAULT_OLLAMA_TIMEOUT_S))
    opener = urlopen_fn or urllib.request.urlopen

    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with opener(req, timeout=req_timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return False, []
        models: list[str] = []
        for entry in data.get("models") or []:
            if isinstance(entry, dict) and str(entry.get("name") or "").strip():
                models.append(str(entry["name"]).strip())
            elif isinstance(entry, str) and entry.strip():
                models.append(entry.strip())
        return True, models
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return False, []


def _extract_param_billions(model_name: str) -> float | None:
    m = _PARAM_SIZE_RE.search(model_name)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _is_embed_model(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _EMBED_MARKERS)


def _is_code_model(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _CODE_MARKERS)


def _fits_ram_tier(model_name: str, local_tier: str) -> bool:
    size_b = _extract_param_billions(model_name)
    if size_b is None:
        return True
    if local_tier == "local_small":
        return size_b <= 9.0
    # local_medium (>=4096 MB) supports up to ~16B models safely on CPU/shared RAM hosts
    return size_b <= 16.0


def _match_local_model(
    task: str,
    installed: list[str],
    *,
    local_tier: str,
    task_prefs: dict[str, list[str] | tuple[str, ...]],
) -> str | None:
    if not installed:
        return None

    candidates = [m for m in installed if _fits_ram_tier(m, local_tier)]
    if not candidates:
        return None

    if task == "embed":
        embed_only = [m for m in candidates if _is_embed_model(m)]
        if not embed_only:
            return None
        prefs = [str(p).lower() for p in task_prefs.get("embed", DEFAULT_TASK_PREFERENCES["embed"])]
        for pref in prefs:
            for cand in embed_only:
                if pref in cand.lower():
                    return cand
        return embed_only[0]

    non_embed = [m for m in candidates if not _is_embed_model(m)]
    if not non_embed:
        return None

    prefs = [str(p).lower() for p in task_prefs.get(task, DEFAULT_TASK_PREFERENCES.get(task, ()))]

    if task == "code":
        code_models = [m for m in non_embed if _is_code_model(m)]
        pool = code_models if code_models else non_embed
        for pref in prefs:
            for cand in pool:
                if pref in cand.lower():
                    return cand
        return pool[0]

    # chat / summarize: prefer general chat models over dedicated coder models when both exist
    general_models = [m for m in non_embed if not _is_code_model(m)]
    pool = general_models if general_models else non_embed
    for pref in prefs:
        for cand in pool:
            if pref in cand.lower():
                return cand
    return pool[0]


def _cloud_model_for_provider(provider: str, cfg: dict[str, Any]) -> str:
    bcfg = cfg.get("brain") or {}
    if provider == "gemini":
        return str(load_cached_gemini_model(cfg) or bcfg.get("gemini_model") or GEMINI_MODEL)
    return str(bcfg.get("primary_model") or "openai/gpt-oss-120b")


def _cloud_provider_block_reason(info: Any) -> str | None:
    if not isinstance(info, dict):
        return None
    if info.get("disabled") is True or info.get("available") is False:
        return "disabled"
    if info.get("cooling_down"):
        rem = info.get("cooldown_remaining_s")
        return f"cooling_down ({int(rem)}s)" if rem else "cooling_down"
    if info.get("cap_reached"):
        return "daily_cap_reached"
    return None


def select_model(
    task_type: str = "chat",
    prefer_local: bool | None = None,
    available_ram_mb: int | None = None,
    ollama_models: list[str] | tuple[str, ...] | None = None,
    breaker_state: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    *,
    probe_ollama: bool = True,
) -> dict[str, Any]:
    """Deterministically select local Ollama, cloud Gemini/Groq, or offline fallback."""
    cfg = config or load_config()
    rcfg = _router_cfg(cfg)

    raw_task = str(task_type or "chat").strip().lower()
    task = raw_task if raw_task in _SUPPORTED_TASKS else "chat"
    use_prefer_local = bool(rcfg.get("prefer_local", True)) if prefer_local is None else bool(prefer_local)
    min_local_ram = int(rcfg.get("min_local_ram_mb", DEFAULT_MIN_LOCAL_RAM_MB))
    medium_local_ram = max(min_local_ram, int(rcfg.get("medium_local_ram_mb", DEFAULT_MEDIUM_LOCAL_RAM_MB)))

    if available_ram_mb is None:
        avail_ram = int((_read_memory_info().get("ram") or {}).get("available_mb", 0))
    else:
        avail_ram = int(available_ram_mb)

    local_eligible = use_prefer_local and (avail_ram >= min_local_ram)
    local_tier = (
        ("local_medium" if avail_ram >= medium_local_ram else "local_small")
        if local_eligible
        else None
    )

    ollama_reachable = False
    installed: list[str] = []
    local_skip_reason = ""

    if not use_prefer_local:
        local_skip_reason = "prefer_local=false"
    elif avail_ram < min_local_ram:
        local_skip_reason = f"available RAM {avail_ram} MB < min_local_ram_mb {min_local_ram} MB"
    else:
        if ollama_models is not None:
            installed = [str(m).strip() for m in ollama_models if str(m).strip()]
            ollama_reachable = len(installed) > 0
        elif probe_ollama:
            ollama_reachable, installed = probe_ollama_models(cfg)
        else:
            installed = []
            ollama_reachable = False
            local_skip_reason = "local Ollama probe skipped"

        if not local_skip_reason:
            if not ollama_reachable or not installed:
                local_skip_reason = "Ollama offline or no installed models"
            else:
                prefs = dict(DEFAULT_TASK_PREFERENCES)
                cfg_prefs = rcfg.get("task_preferences")
                if isinstance(cfg_prefs, dict):
                    prefs.update(cfg_prefs)
                picked_local = _match_local_model(
                    task,
                    installed,
                    local_tier=local_tier or "local_small",
                    task_prefs=prefs,
                )
                if picked_local is not None:
                    return sanitize_record(
                        {
                            "ok": True,
                            "task_type": task,
                            "provider": "ollama",
                            "model": picked_local,
                            "tier": local_tier,
                            "reason": f"Selected local {local_tier} model '{picked_local}' for task={task} (RAM {avail_ram} MB >= {min_local_ram} MB).",
                            "available_ram_mb": avail_ram,
                            "constraints": {
                                "prefer_local": use_prefer_local,
                                "min_local_ram_mb": min_local_ram,
                                "medium_local_ram_mb": medium_local_ram,
                                "local_eligible": True,
                                "ollama_reachable": True,
                                "ollama_models_count": len(installed),
                                "skipped_providers": {},
                            },
                        },
                        preserve_home=True,
                    )
                local_skip_reason = f"no installed local model fits task={task} under {local_tier}"

    # Evaluate cloud providers honoring circuit breaker & daily caps
    health = breaker_state if breaker_state is not None else get_provider_health_summary(cfg)
    skipped_providers: dict[str, str] = {}
    cloud_candidates = (
        ("gemini", "cloud_primary"),
        ("groq", "cloud_secondary"),
    )
    for pname, tier_name in cloud_candidates:
        block_reason = _cloud_provider_block_reason(health.get(pname))
        if block_reason is not None:
            skipped_providers[pname] = block_reason
            continue
        model_id = _cloud_model_for_provider(pname, cfg)
        skip_bits = [local_skip_reason] + [f"{k}={v}" for k, v in skipped_providers.items()]
        reason_txt = "; ".join(bit for bit in skip_bits if bit)
        return sanitize_record(
            {
                "ok": True,
                "task_type": task,
                "provider": pname,
                "model": model_id,
                "tier": tier_name,
                "reason": f"Routed to {tier_name} ({pname}: {model_id}) because {reason_txt}.",
                "available_ram_mb": avail_ram,
                "constraints": {
                    "prefer_local": use_prefer_local,
                    "min_local_ram_mb": min_local_ram,
                    "medium_local_ram_mb": medium_local_ram,
                    "local_eligible": local_eligible,
                    "ollama_reachable": ollama_reachable,
                    "ollama_models_count": len(installed),
                    "skipped_providers": skipped_providers,
                },
            },
            preserve_home=True,
        )

    skip_summary = "; ".join([local_skip_reason] + [f"{k}={v}" for k, v in skipped_providers.items()])
    return sanitize_record(
        {
            "ok": True,
            "task_type": task,
            "provider": "offline_fallback",
            "model": None,
            "tier": "offline_fallback",
            "reason": f"Using deterministic offline_fallback: {skip_summary}.",
            "available_ram_mb": avail_ram,
            "constraints": {
                "prefer_local": use_prefer_local,
                "min_local_ram_mb": min_local_ram,
                "medium_local_ram_mb": medium_local_ram,
                "local_eligible": local_eligible,
                "ollama_reachable": ollama_reachable,
                "ollama_models_count": len(installed),
                "skipped_providers": skipped_providers,
            },
        },
        preserve_home=True,
    )


def format_router_status_line(decision: dict[str, Any] | None) -> str:
    """Format concise single-line `Router:` summary for ./jarvis-status."""
    d = decision or {}
    provider = str(d.get("provider") or "offline_fallback")
    tier = str(d.get("tier") or "offline_fallback")
    model = d.get("model") or "none"
    ram = d.get("available_ram_mb", "?")
    return f"Router: {provider}/{model} (tier={tier}, avail_ram={ram}MB)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis route",
        description="Evaluate hardware-adaptive local/cloud model routing decision.",
    )
    parser.add_argument(
        "--task",
        default="chat",
        choices=_SUPPORTED_TASKS,
        help="Task category for routing (chat, code, summarize, embed)",
    )
    parser.add_argument(
        "--cloud-only",
        action="store_true",
        help="Prefer cloud providers even when local RAM/Ollama are available",
    )
    parser.add_argument(
        "--ram-mb",
        type=int,
        default=None,
        help="Override detected available RAM in MB",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Skip HTTP probe to local Ollama /api/tags",
    )
    parser.add_argument("--json", action="store_true", help="Output routing decision as JSON")

    args = parser.parse_args(argv)
    cfg = load_config()
    decision = select_model(
        task_type=args.task,
        prefer_local=False if args.cloud_only else None,
        available_ram_mb=args.ram_mb,
        config=cfg,
        probe_ollama=not args.no_probe,
    )
    if args.json:
        print(json.dumps(decision, indent=2, ensure_ascii=False))
    else:
        print(
            f"=== JARVIS MODEL ROUTER ({decision['task_type']}) ===\n"
            f"Provider: {decision['provider']} | Model: {decision['model'] or 'none'} | Tier: {decision['tier']}\n"
            f"RAM Avail: {decision['available_ram_mb']} MB | Reason: {decision['reason']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

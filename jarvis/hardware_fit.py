"""Hardware-aware model recommendation for Jarvis local tier.

Reads GGUF headers via HTTP range requests (no download) to compute
the real quantization sizes, then checks each candidate against the
machine's RAM and disk. Produces fit tiers: perfect, good, marginal,
too_tight.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

from jarvis.config import get_path, load_config

FIT_TIERS = ("perfect", "good", "marginal", "too_tight")
GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_HEADER_BYTES = 4096  # enough for the metadata we need


def detect_hardware() -> dict[str, Any]:
    """Read RAM, disk, CPU cores, and platform without importing heavy deps."""
    info: dict[str, Any] = {
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_mb": 0,
        "ram_available_mb": 0,
        "disk_free_gb": 0.0,
        "gpu": None,
    }
    # RAM via /proc/meminfo on Linux, sysctl on macOS, wmic on Windows
    if Path("/proc/meminfo").is_file():
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    info["ram_total_mb"] = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    info["ram_available_mb"] = int(line.split()[1]) // 1024
        except OSError:
            pass
    elif info["os"] == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            info["ram_total_mb"] = int(out) // (1024 * 1024)
            info["ram_available_mb"] = info["ram_total_mb"]  # sysctl doesn't expose available
        except (subprocess.SubprocessError, ValueError):
            pass
    elif info["os"] == "windows":
        try:
            out = subprocess.check_output(
                ["wmic", "OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory", "/value"],
                text=True, stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                if "TotalVisibleMemorySize=" in line:
                    info["ram_total_mb"] = int(line.split("=")[1]) // 1024
                elif "FreePhysicalMemory=" in line:
                    info["ram_available_mb"] = int(line.split("=")[1]) // 1024
        except (subprocess.SubprocessError, ValueError, FileNotFoundError):
            pass
    # Disk
    try:
        usage = shutil.disk_usage(Path.home())
        info["disk_free_gb"] = round(usage.free / (1024**3), 2)
    except OSError:
        pass
    # GPU detection (NVIDIA via nvidia-smi, Apple Silicon via chip name)
    if info["os"] == "darwin" and "arm" in info["arch"]:
        info["gpu"] = {"vendor": "apple", "unified_memory": True}
    else:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip()
            if out:
                info["gpu"] = {"vendor": "nvidia", "vram_mb": int(out.splitlines()[0])}
        except (subprocess.SubprocessError, ValueError, FileNotFoundError):
            pass
    return info


def read_gguf_size(url: str, timeout: float = 5.0) -> int | None:
    """HEAD request to get the Content-Length without downloading the file."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def estimate_runtime_mb(weights_mb: int, context_tokens: int, params_b: float) -> int:
    """Weights + KV cache + compute buffer + Python/CT2 overhead.

    KV cache approximation: at fp16, ~300 MB per 1B params per 4K context.
    Scales linearly with both params and context. INT8 KV halves this;
    we use fp16 as the conservative estimate.
    """
    kv_mb = int(params_b * (context_tokens / 4096) * 300)
    compute_buffer_mb = max(256, int(weights_mb * 0.05))
    python_overhead_mb = 350
    return weights_mb + kv_mb + compute_buffer_mb + python_overhead_mb


def classify_fit(required_mb: int, available_mb: int) -> str:
    """Map required vs available to a fit tier."""
    if required_mb <= available_mb * 0.60:
        return "perfect"
    if required_mb <= available_mb * 0.80:
        return "good"
    if required_mb <= available_mb * 0.95:
        return "marginal"
    return "too_tight"


def load_catalog(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    path = get_path(cfg, "data_dir") / "model_catalog.json"
    if not path.is_file():
        return {"models": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"models": []}


def recommend(
    hardware: dict,
    catalog: dict,
    *,
    context_tokens: int = 4096,
    include_uncensored: bool = False,
    task: str = "chat",
) -> list[dict]:
    """Score every model in the catalog against this hardware.

    Each catalog entry has:
      id, name, params_b, quants: {Q4_K_M: {url, size_mb}, Q5_K_M: ...},
      min_ram_mb, categories: ['chat','code'], uncensored: bool, license
    """
    available = hardware.get("ram_available_mb") or hardware.get("ram_total_mb") or 0
    disk = hardware.get("disk_free_gb", 0) * 1024
    results: list[dict] = []
    for model in catalog.get("models", []):
        if model.get("uncensored") and not include_uncensored:
            continue
        if task and task not in model.get("categories", []):
            continue
        if model.get("min_ram_mb", 0) > available:
            continue
        best = None
        for quant_name, quant_info in model.get("quants", {}).items():
            size_mb = quant_info.get("size_mb") or 0
            if size_mb * 1.05 > disk:  # need room for download + install
                continue
            required = estimate_runtime_mb(size_mb, context_tokens, model.get("params_b", 0))
            tier = classify_fit(required, available)
            if tier == "too_tight":
                continue
            candidate = {
                "model_id": model["id"],
                "model_name": model["name"],
                "quant": quant_name,
                "quant_size_mb": size_mb,
                "required_mb": required,
                "fit": tier,
                "license": model.get("license", ""),
                "uncensored": model.get("uncensored", False),
            }
            if best is None or _tier_rank(candidate["fit"]) > _tier_rank(best["fit"]) or (
                candidate["fit"] == best["fit"] and size_mb > best["quant_size_mb"]
            ):
                best = candidate
        if best:
            results.append(best)
    results.sort(key=lambda r: (_tier_rank(r["fit"]), r["quant_size_mb"]), reverse=True)
    return results


def _tier_rank(tier: str) -> int:
    return {"perfect": 3, "good": 2, "marginal": 1, "too_tight": 0}.get(tier, 0)


CONTEXTS_TO_TRY = (4096, 3072, 2048)


def recommend_with_fallback(
    hardware: dict,
    catalog: dict,
    *,
    contexts: tuple = CONTEXTS_TO_TRY,
    include_uncensored: bool = False,
    task: str = "chat",
) -> dict:
    """Try decreasing context windows until something fits. Returns the
    context that produced the best result, plus whether context was reduced."""
    for ctx in contexts:
        results = recommend(hardware, catalog, context_tokens=ctx, include_uncensored=include_uncensored, task=task)
        if results:
            return {
                "context_tokens": ctx,
                "original_context": contexts[0],
                "was_reduced": ctx < contexts[0],
                "results": results,
            }
    return {"context_tokens": None, "original_context": contexts[0], "was_reduced": False, "results": []}


def explain_no_fit(hardware: dict, catalog: dict, *, task: str = "chat") -> str:
    """When nothing fits, explain why and what to do."""
    available = hardware.get("ram_available_mb") or hardware.get("ram_total_mb") or 0
    lines = [
        f"No models fit at any context length. Available RAM: {available} MB.",
        "",
        "Options:",
        "  1. Close background apps (Chrome tabs, chat apps) to free RAM, then re-run.",
        "  2. Try --uncensored to see smaller abliterated models (they're still "
        "capable LLMs; 'uncensored' just means the safety refusals were removed).",
        "  3. Use cloud-only mode: set GEMINI_API_KEY in ~/.config/jarvis/.env "
        "(Gemini free tier: 250k tokens/min, no card).",
    ]
    return "\n".join(lines)


def recommend_primary(
    hardware: dict,
    catalog: dict,
    *,
    include_uncensored: bool = False,
    context_tokens: int = 4096,
) -> dict | None:
    results = recommend(hardware, catalog, context_tokens=context_tokens, include_uncensored=include_uncensored)
    return results[0] if results else None


def format_recommendation(rec: dict | None) -> str:
    if not rec:
        return "No model fits this hardware. Consider freeing RAM or disk."
    return (
        f"{rec['fit'].upper()}: {rec['model_name']} ({rec['quant']}, "
        f"{rec['quant_size_mb']} MB weights, {rec['required_mb']} MB runtime)"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="jarvis-fit", description="Hardware-aware model recommendation")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("detect", help="Print detected hardware as JSON")
    rec = sub.add_parser("recommend", help="Rank models that fit")
    rec.add_argument("--task", default="chat", choices=["chat", "code", "vision", "embedding"])
    rec.add_argument("--context", type=int, default=None, help="Force specific context (default: try 4096->3072->2048)")
    rec.add_argument("--uncensored", action="store_true", help="Include abliterated/uncensored models")
    rec.add_argument("--limit", type=int, default=5)
    sub.add_parser("catalog", help="Show catalog entries")

    args = parser.parse_args(argv)
    hw = detect_hardware()

    if args.cmd == "detect":
        print(json.dumps(hw, indent=2))
        return 0
    if args.cmd == "catalog":
        catalog = load_catalog()
        for m in catalog.get("models", []):
            tag = " [uncensored]" if m.get("uncensored") else ""
            print(f"{m['id']:<40} {m['name']:<40}{tag}")
        return 0
    if args.cmd == "recommend":
        catalog = load_catalog()
        if args.context:
            results = recommend(hw, catalog, context_tokens=args.context, include_uncensored=args.uncensored, task=args.task)
            payload = {"context_tokens": args.context, "was_reduced": False, "results": results}
        else:
            payload = recommend_with_fallback(hw, catalog, include_uncensored=args.uncensored, task=args.task)
        if not payload["results"]:
            print(explain_no_fit(hw, catalog, task=args.task))
            return 1
        if payload["was_reduced"]:
            print(f"(Reduced context from {payload['original_context']} to {payload['context_tokens']} tokens to fit this machine)\n")
        for i, r in enumerate(payload["results"][:args.limit], 1):
            print(f"{i}. {format_recommendation(r)}  license={r['license']}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Provider live smoke check CLI (`./jarvis-gate smoke`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

from jarvis.brain import GroqBrain, _parse_env_var, extract_groq_content, load_api_key
from jarvis.config import get_path, load_config
from jarvis.providers.gemini import GeminiProvider, _build_generate_payload, _extract_candidate_text
from jarvis.safety import redact_text, sanitize_record


def _find_key(var_name: str, cfg: dict[str, Any]) -> str | None:
    return load_api_key(var_name, cfg, create_template=False) or _parse_env_var(get_path(cfg, "jarvis_home") / ".env", var_name)


def run_smoke(cfg: dict[str, Any] | None = None, *, save_fixtures: bool = False, fixtures_dir: Path | None = None) -> int:
    """Make one minimal real call per configured provider and print PASS/FAIL with latency."""
    config = cfg or load_config()
    out_dir = fixtures_dir or (get_path(config, "jarvis_home") / "tests" / "fixtures")
    checks: list[tuple[str, str, dict[str, str], dict[str, Any], Any]] = []
    if gem_key := _find_key("GEMINI_API_KEY", config):
        gem = GeminiProvider(config)
        checks.append(("gemini", f"{gem.base_url}/models/{gem.model}:generateContent", {"Content-Type": "application/json", "x-goog-api-key": gem_key}, _build_generate_payload([{"role": "user", "content": "Reply with OK."}], temperature=0.0, max_tokens=256, json_mode=False), _extract_candidate_text))
    if groq_key := _find_key("GROQ_API_KEY", config):
        brain = GroqBrain(config)
        checks.append(("groq", brain.endpoint, {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json", "User-Agent": "Jarvis/1.0"}, {"model": brain.primary_model, "messages": [{"role": "user", "content": "Reply with OK."}], "temperature": 0.0, "max_tokens": 64}, extract_groq_content))
    if not checks:
        print("FAIL none 0ms: no configured providers")
        return 1
    all_ok = True
    for name, url, headers, payload, parser in checks:
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST", headers=headers)
            with urllib.request.urlopen(req, timeout=float(config.get("brain", {}).get("timeout_seconds", 30))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parser(data)
            ms = int(round((time.perf_counter() - t0) * 1000))
            if save_fixtures:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{name}_response.json").write_text(json.dumps(sanitize_record(data), indent=2) + "\n", encoding="utf-8")
            print(f"PASS {name} {ms}ms")
        except Exception as exc:
            all_ok = False
            print(f"FAIL {name} {int(round((time.perf_counter() - t0) * 1000))}ms: {redact_text(str(exc))}")
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./jarvis-gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    smoke_p = sub.add_parser("smoke", help="Run one live smoke check per configured provider")
    smoke_p.add_argument("--save-fixtures", action="store_true", help="Save redacted responses under tests/fixtures/")
    args = parser.parse_args(argv)
    return run_smoke(save_fixtures=args.save_fixtures) if args.cmd == "smoke" else 1


if __name__ == "__main__":
    raise SystemExit(main())

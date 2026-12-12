"""Cross-platform unified CLI dispatcher for packaged Jarvis entrypoints."""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any

from jarvis import __version__

ENTRYPOINTS: dict[str, str] = {
    "bundle": "jarvis.diagnostics:bundle_main",
    "inspect": "jarvis.diagnostics:inspect_main",
    "diag": "jarvis.diagnostics:main",
    "enroll": "jarvis.enroll:main",
    "heartbeat": "jarvis.heartbeat:main",
    "lease": "jarvis.heartbeat:lease_main",
    "propose": "jarvis.self_improve:main",
    "route": "jarvis.model_router:main",
    "sec-audit": "jarvis.security_audit:main",
    "status": "jarvis.project_status:main",
    "dashboard": "jarvis.web_dashboard:main",
    "voice": "jarvis.voice:main",
    "worker": "jarvis.lease_worker:main",
}


def resolve_entrypoint(target: str) -> Any:
    """Resolve `module.path:callable_name` safely without heavy top-level imports."""
    module_name, _, attr_name = target.partition(":")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid entrypoint specification: {target!r}")
    mod = importlib.import_module(module_name)
    fn = getattr(mod, attr_name)
    if not callable(fn):
        raise TypeError(f"Entrypoint target {target!r} is not callable")
    return fn


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ENTRYPOINTS:
        fn = resolve_entrypoint(ENTRYPOINTS[raw_argv[0]])
        forwarded = raw_argv[1:]
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return int(fn(forwarded) or 0)

    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Unified cross-platform CLI for Jarvis diagnostics, status, dashboard, proposals, and security.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=[*sorted(ENTRYPOINTS.keys()), "version"],
        help="Subcommand to run (bundle, diag, enroll, heartbeat, lease, propose, route, sec-audit, status, dashboard, worker, version)",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected subcommand",
    )

    parsed = parser.parse_args(raw_argv)
    if not parsed.command:
        parser.print_help()
        return 0
    if parsed.command == "version":
        print(f"jarvis {__version__}")
        return 0

    fn = resolve_entrypoint(ENTRYPOINTS[parsed.command])
    forwarded = list(parsed.args or [])
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return int(fn(forwarded) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

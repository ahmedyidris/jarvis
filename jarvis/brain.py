"""Cloud brain client for Jarvis supporting Gemini -> Groq -> local/offline fallback.

Reads API keys strictly from environment variables or ~/.config/jarvis/.env (mode 600).
Provider order defaults to: gemini -> groq -> local (offline fallback).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import socket
import stat
import time
from typing import Any
import urllib.error
import urllib.request

from jarvis.config import get_path, load_config, setup_logger
from jarvis.providers.gemini import (
    GEMINI_MODEL,
    GeminiMissingKeyError,
    GeminiProvider,
    GeminiProviderError,
    load_cached_gemini_model,
)

PROVIDER_ORDER = ("gemini", "groq", "local")

TEMPLATE_ENV_CONTENT = (
    "# Jarvis secrets file (permissions must stay 600).\n"
    "# Google Gemini API key (free tier, 250k TPM, no credit card required):\n"
    "GEMINI_API_KEY=\n"
    "# Uncomment the line below and paste your free Groq API key:\n"
    "# GROQ_API_KEY=your_groq_api_key_here\n"
    "# Optional Telegram control bot (outbound HTTPS long-polling only):\n"
    "# TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here\n"
    "# TELEGRAM_CHAT_ID=your_numeric_chat_id_here\n"
)

PLACEHOLDER_VALUES = {
    "",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
    "your_telegram_bot_token_here",
    "your_numeric_chat_id_here",
    "changeme",
    "none",
    "null",
}


@dataclass
class BrainResult:
    """Structured result returned by Brain provider calls."""

    ok: bool
    offline: bool
    content: str
    model: str | None
    error: str | None = None
    attempts: int = 0
    parsed_json: dict[str, Any] | list[Any] | None = None
    provider: str | None = None
    latency_ms: int | None = None


def _approx_tokens(text: str) -> int:
    """Rough stdlib token estimate (~4 chars/token) for telemetry logging."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def _approx_prompt_tokens(messages: list[dict[str, str]]) -> int:
    return sum(_approx_tokens(f"{m.get('role', '')}: {m.get('content', '')}") for m in messages)


def ensure_env_template(env_path: Path) -> bool:
    """Ensure ~/.config/jarvis exists (700) and .env template exists (600).

    Returns True if a new template file was created, False if it already existed
    or could not be created in the current environment.
    """
    try:
        env_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(env_path.parent, 0o700)
        if env_path.exists():
            return False
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, TEMPLATE_ENV_CONTENT.encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(env_path, 0o600)
        return True
    except OSError:
        return False


def _parse_env_var(env_path: Path, var_name: str, logger: logging.Logger | None = None) -> str | None:
    if not env_path.is_file():
        return None
    try:
        mode = stat.S_IMODE(env_path.stat().st_mode)
        if mode & 0o077 and logger:
            logger.warning(
                "Env file %s has permissive mode %o; run chmod 600 %s",
                env_path,
                mode,
                env_path,
            )
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        if logger:
            logger.warning("Could not read %s: %s", env_path, exc)
        return None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != var_name:
            continue
        cleaned = value.strip().strip('"').strip("'").strip()
        if cleaned.lower() in PLACEHOLDER_VALUES:
            return None
        return cleaned
    return None


def _parse_env_file(env_path: Path, logger: logging.Logger | None = None) -> str | None:
    return _parse_env_var(env_path, "GROQ_API_KEY", logger=logger)


def load_api_key(
    var_name: str,
    cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
    create_template: bool = True,
) -> str | None:
    """Return API key `var_name` from environment or ~/.config/jarvis/.env, else None."""
    env_key = os.environ.get(var_name, "").strip()
    if env_key and env_key.lower() not in PLACEHOLDER_VALUES:
        return env_key

    config = cfg or load_config()
    env_path = get_path(config, "env_file")
    if create_template and not env_path.exists():
        ensure_env_template(env_path)
    return _parse_env_var(env_path, var_name, logger=logger)


def load_groq_api_key(
    cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
    create_template: bool = True,
) -> str | None:
    """Return GROQ_API_KEY from environment or ~/.config/jarvis/.env, else None."""
    return load_api_key("GROQ_API_KEY", cfg=cfg, logger=logger, create_template=create_template)


def load_gemini_api_key(
    cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
    create_template: bool = True,
) -> str | None:
    """Return GEMINI_API_KEY from environment or ~/.config/jarvis/.env, else None."""
    return load_api_key("GEMINI_API_KEY", cfg=cfg, logger=logger, create_template=create_template)


def extract_groq_content(data: dict[str, Any]) -> str:
    """Extract assistant text content from a Groq/OpenAI chat completion JSON payload."""
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Groq response contained no choices")
    content = choices[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Groq response message content was empty")
    return content.strip()


def extract_json_payload(text: str) -> dict[str, Any] | list[Any] | None:
    """Parse JSON from a raw model response, tolerating markdown code fences."""
    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    brace_start = stripped.find("{")
    brace_end = stripped.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(stripped[brace_start : brace_end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


class GroqBrain:
    """Resilient brain client registered in order: gemini -> groq -> local fallback."""

    def __init__(self, cfg: dict[str, Any] | None = None, logger: logging.Logger | None = None):
        self.cfg = cfg or load_config()
        self.logger = logger or setup_logger(
            "jarvis.brain",
            get_path(self.cfg, "logs_dir") / "brain.log",
        )
        brain_cfg = self.cfg.get("brain", {})
        self.endpoint = str(
            brain_cfg.get("endpoint", "https://api.groq.com/openai/v1/chat/completions")
        )
        self.primary_model = str(brain_cfg.get("primary_model", "openai/gpt-oss-120b"))
        self.fallback_model = str(brain_cfg.get("fallback_model", "llama-3.3-70b-versatile"))
        self.timeout_seconds = float(brain_cfg.get("timeout_seconds", 30))
        self.max_retries = max(1, int(brain_cfg.get("max_retries", 3)))
        self.backoff_base_seconds = float(brain_cfg.get("backoff_base_seconds", 1.5))
        self.default_temperature = float(brain_cfg.get("temperature", 0.2))
        self.default_max_tokens = int(brain_cfg.get("max_tokens", 512))
        self.provider_order = tuple(brain_cfg.get("provider_order", PROVIDER_ORDER))
        self.gemini_provider = GeminiProvider(self.cfg, logger=self.logger)

    def _models_to_try(self) -> list[str]:
        models = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models.append(self.fallback_model)
        return models

    def _post_chat(
        self,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "Jarvis/1.0 (local-assistant)",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        return extract_groq_content(json.loads(raw))

    def _log_call_metrics(
        self,
        *,
        provider: str,
        model: str | None,
        status: str,
        latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        self.logger.info(
            "Brain call provider=%s model=%s status=%s latency_ms=%d approx_tokens_in=%d approx_tokens_out=%d approx_tokens_total=%d",
            provider,
            model or "none",
            status,
            latency_ms,
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
        )

    def _chat_gemini(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> BrainResult:
        prompt_tokens = _approx_prompt_tokens(messages)
        started = time.perf_counter()
        try:
            content, model_used, attempts = self.gemini_provider.chat(
                messages,
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            out_tokens = _approx_tokens(content)
            parsed = extract_json_payload(content) if json_mode else None
            self._log_call_metrics(
                provider="gemini",
                model=model_used,
                status="ok",
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=out_tokens,
            )
            return BrainResult(
                ok=True,
                offline=False,
                content=content,
                model=model_used,
                attempts=attempts,
                parsed_json=parsed,
                provider="gemini",
                latency_ms=latency_ms,
            )
        except GeminiMissingKeyError as exc:
            msg = str(exc)
            self.logger.info("Gemini skipped (%s); falling back to next provider.", msg)
            return BrainResult(ok=False, offline=True, content="", model=None, error=msg, provider="gemini")
        except GeminiProviderError as exc:
            latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            msg = str(exc)
            self._log_call_metrics(
                provider="gemini",
                model=getattr(self.gemini_provider, "model", None),
                status="error",
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
            )
            self.logger.warning("Gemini failed (%s); falling back to next provider.", msg)
            return BrainResult(
                ok=False,
                offline=True,
                content="",
                model=None,
                error=msg,
                provider="gemini",
                latency_ms=latency_ms,
            )

    def _chat_groq(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> BrainResult:
        api_key = load_groq_api_key(self.cfg, logger=self.logger, create_template=True)
        if not api_key:
            msg = "GROQ_API_KEY not configured."
            self.logger.info(msg)
            return BrainResult(ok=False, offline=True, content="", model=None, error=msg, provider="groq")

        prompt_tokens = _approx_prompt_tokens(messages)
        total_attempts = 0
        last_error = "Unknown error"
        last_latency_ms = 0

        for model in self._models_to_try():
            use_json_mode = json_mode
            for attempt in range(self.max_retries):
                total_attempts += 1
                started = time.perf_counter()
                try:
                    content = self._post_chat(
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=use_json_mode,
                    )
                    latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
                    out_tokens = _approx_tokens(content)
                    parsed = extract_json_payload(content) if json_mode else None
                    self._log_call_metrics(
                        provider="groq",
                        model=model,
                        status="ok",
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=out_tokens,
                    )
                    return BrainResult(
                        ok=True,
                        offline=False,
                        content=content,
                        model=model,
                        attempts=total_attempts,
                        parsed_json=parsed,
                        provider="groq",
                        latency_ms=latency_ms,
                    )
                except urllib.error.HTTPError as exc:
                    last_latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:300]
                    except OSError:
                        pass
                    last_error = f"HTTP {exc.code} from Groq ({model})"
                    self._log_call_metrics(
                        provider="groq",
                        model=model,
                        status=f"http_{exc.code}",
                        latency_ms=last_latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=0,
                    )
                    self.logger.warning("%s: %s", last_error, err_body)

                    if exc.code in (401, 403):
                        return BrainResult(
                            ok=False,
                            offline=True,
                            content="",
                            model=None,
                            error=f"Groq authentication failed (HTTP {exc.code}); offline fallback.",
                            attempts=total_attempts,
                            provider="groq",
                            latency_ms=last_latency_ms,
                        )
                    if exc.code == 400 and use_json_mode:
                        # Some models reject json_object response_format; retry without it.
                        use_json_mode = False
                        continue
                    if exc.code == 404:
                        break
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = self.backoff_base_seconds * (2**attempt)
                    if retry_after and retry_after.isdigit():
                        delay = min(10.0, max(delay, float(retry_after)))
                    if attempt + 1 < self.max_retries:
                        time.sleep(delay)
                except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError) as exc:
                    last_latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
                    last_error = f"{type(exc).__name__}: {exc}"
                    self._log_call_metrics(
                        provider="groq",
                        model=model,
                        status="error",
                        latency_ms=last_latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=0,
                    )
                    self.logger.warning("Brain request error (%s, attempt %d): %s", model, attempt + 1, last_error)
                    if attempt + 1 < self.max_retries:
                        time.sleep(self.backoff_base_seconds * (2**attempt))

        return BrainResult(
            ok=False,
            offline=True,
            content="",
            model=None,
            error=last_error,
            attempts=total_attempts,
            provider="groq",
            latency_ms=last_latency_ms,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> BrainResult:
        """Send chat messages across registered providers: gemini -> groq -> local fallback."""
        temp = self.default_temperature if temperature is None else temperature
        tokens = self.default_max_tokens if max_tokens is None else max_tokens
        errors: list[str] = []
        total_attempts = 0

        for provider_name in self.provider_order:
            if provider_name == "gemini":
                res = self._chat_gemini(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens)
            elif provider_name == "groq":
                res = self._chat_groq(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens)
            elif provider_name == "local":
                break
            else:
                continue

            total_attempts += res.attempts
            if res.ok:
                res.attempts = total_attempts
                return res
            if res.error:
                errors.append(res.error)

        summary = "; ".join(errors) if errors else "no API keys configured"
        offline_msg = f"Running in offline mode ({summary})."
        self.logger.warning(offline_msg)
        return BrainResult(
            ok=False,
            offline=True,
            content="",
            model=None,
            error=offline_msg,
            attempts=total_attempts,
            provider="local",
        )

    def ask_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> BrainResult:
        """Convenience wrapper requesting a JSON object from Groq."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        result = self.chat(
            messages,
            json_mode=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if result.ok and result.parsed_json is None:
            result.parsed_json = extract_json_payload(result.content)
        return result


def get_brain_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return non-secret status information for diagnostics and digests."""
    config = cfg or load_config()
    gemini_key = load_gemini_api_key(config, create_template=False)
    groq_key = load_groq_api_key(config, create_template=False)
    brain_cfg = config.get("brain", {})
    explicit_gemini = brain_cfg.get("gemini_model")
    active_gemini_model = (
        load_cached_gemini_model(config, configured_override=str(explicit_gemini) if explicit_gemini else None)
        or explicit_gemini
        or GEMINI_MODEL
    )
    return {
        "mode": "online-ready" if (gemini_key or groq_key) else "offline",
        "key_configured": bool(gemini_key or groq_key),
        "provider_order": list(brain_cfg.get("provider_order", PROVIDER_ORDER)),
        "gemini_configured": bool(gemini_key),
        "gemini_model": active_gemini_model,
        "groq_configured": bool(groq_key),
        "primary_model": brain_cfg.get("primary_model"),
        "fallback_model": brain_cfg.get("fallback_model"),
        "env_file": str(get_path(config, "env_file")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Groq Brain CLI")
    parser.add_argument("--status", action="store_true", help="Print key/offline status without printing secrets")
    parser.add_argument("--prompt", type=str, help="Send a test prompt to the brain")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.status or not args.prompt:
        print(json.dumps(get_brain_status(cfg), indent=2))
        if not args.prompt:
            return 0

    brain = GroqBrain(cfg)
    res = brain.chat([{"role": "user", "content": args.prompt}])
    if res.ok:
        print(f"[{res.model}] {res.content}")
        return 0
    print(f"[offline] {res.error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

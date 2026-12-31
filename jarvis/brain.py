"""Cloud brain client for Jarvis supporting Groq -> Gemini -> OpenRouter -> local/offline fallback.

Reads API keys strictly from environment variables or ~/.config/jarvis/.env (mode 600).
Provider order defaults to: groq -> gemini -> openrouter -> local (offline fallback).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import socket
import stat
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from jarvis.config import get_path, load_config, setup_logger
from jarvis.safety import redact_text, sanitize_record
from jarvis.providers.gemini import (
    GEMINI_MODEL,
    GeminiMissingKeyError,
    GeminiProvider,
    GeminiProviderError,
    load_cached_gemini_model,
)

PROVIDER_ORDER = ("groq", "gemini", "openrouter", "local")
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

TEMPLATE_ENV_CONTENT = (
    "# Jarvis secrets file (permissions must stay 600).\n"
    "# Google Gemini API key (free tier, 250k TPM, no credit card required):\n"
    "GEMINI_API_KEY=\n"
    "# Uncomment the line below and paste your free Groq API key:\n"
    "# GROQ_API_KEY=your_groq_api_key_here\n"
    "# Optional Telegram control bot (outbound HTTPS long-polling only):\n"
    "# TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here\n"
    "# TELEGRAM_CHAT_ID=your_numeric_chat_id_here\n"
    "# Optional Local Web Dashboard bearer token (auto-generated on CLI start):\n"
    "# JARVIS_DASHBOARD_TOKEN=your_dashboard_token_here\n"
)

PLACEHOLDER_VALUES = {
    "",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
    "your_telegram_bot_token_here",
    "your_numeric_chat_id_here",
    "your_dashboard_token_here",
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


DEFAULT_BREAKER_THRESHOLD = 3
DEFAULT_BREAKER_COOLDOWN_SECONDS = 300.0
DEFAULT_DAILY_CAPS = {"gemini": 200, "groq": 500, "openrouter": 200}


def resolve_provider_health_path(cfg: dict[str, Any] | None = None) -> Path:
    config = cfg or load_config()
    return get_path(config, "data_dir") / "provider_health.json"


def _breaker_cfg(cfg: dict[str, Any]) -> tuple[int, float, dict[str, int]]:
    cb = (cfg.get("brain") or {}).get("circuit_breaker") or {}
    threshold = max(1, int(cb.get("failure_threshold", DEFAULT_BREAKER_THRESHOLD)))
    cooldown = max(1.0, float(cb.get("cooldown_seconds", DEFAULT_BREAKER_COOLDOWN_SECONDS)))
    raw_caps = cb.get("daily_caps") if isinstance(cb.get("daily_caps"), dict) else {}
    caps = {k: int(raw_caps.get(k, v)) for k, v in DEFAULT_DAILY_CAPS.items()}
    return threshold, cooldown, caps


def _load_provider_health(cfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve_provider_health_path(cfg)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_provider_health(cfg: dict[str, Any], state: dict[str, Any]) -> None:
    path = resolve_provider_health_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(sanitize_record(state, preserve_home=True), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_provider_entry(entry: Any, today: str) -> dict[str, Any]:
    rec = dict(entry) if isinstance(entry, dict) else {}
    if rec.get("date") != today:
        rec["date"] = today
        rec["calls_today"] = 0
    return {
        "date": today,
        "calls_today": int(rec.get("calls_today") or 0),
        "consecutive_failures": int(rec.get("consecutive_failures") or 0),
        "cooldown_until_epoch": float(rec.get("cooldown_until_epoch") or 0.0),
        "cooldown_until_iso": rec.get("cooldown_until_iso"),
        "last_status": rec.get("last_status") or "idle",
        "last_error": rec.get("last_error"),
    }


def get_provider_health_summary(
    cfg: dict[str, Any] | None = None,
    *,
    now_epoch: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Return per-provider daily calls, caps, failures, and active cooldown remaining."""
    config = cfg or load_config()
    now = time.time() if now_epoch is None else float(now_epoch)
    today = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
    _, _, caps = _breaker_cfg(config)
    state = _load_provider_health(config)
    summary: dict[str, dict[str, Any]] = {}
    for pname in ("gemini", "groq", "openrouter"):
        rec = _normalize_provider_entry(state.get(pname), today)
        rem = max(0, int(round(rec["cooldown_until_epoch"] - now))) if rec["cooldown_until_epoch"] > now else 0
        cap = int(caps.get(pname, 0))
        summary[pname] = {
            "date": today,
            "calls_today": rec["calls_today"],
            "daily_cap": cap,
            "cap_reached": bool(cap > 0 and rec["calls_today"] >= cap),
            "consecutive_failures": rec["consecutive_failures"],
            "cooling_down": rem > 0,
            "cooldown_remaining_s": rem,
            "cooldown_until_iso": rec["cooldown_until_iso"] if rem > 0 else None,
            "last_status": rec["last_status"],
        }
    return summary


def format_provider_health_line(summary: dict[str, dict[str, Any]]) -> str:
    """Format compact provider daily call counts and active cooldowns for ./jarvis-status."""
    parts: list[str] = []
    for pname in ("gemini", "groq", "openrouter"):
        info = summary.get(pname) or {}
        calls = int(info.get("calls_today", 0))
        cap = int(info.get("daily_cap", 0))
        cap_txt = f"{calls}/{cap}" if cap > 0 else str(calls)
        if info.get("cooling_down"):
            state_txt = f"cooldown {int(info.get('cooldown_remaining_s', 0))}s"
        elif info.get("cap_reached"):
            state_txt = "cap_hit"
        else:
            state_txt = "ok"
        parts.append(f"{pname}={cap_txt} ({state_txt})")
    return "Providers: " + ", ".join(parts)


class GroqBrain:
    """Resilient brain client registered in order: groq -> gemini -> openrouter -> local fallback."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        logger: logging.Logger | None = None,
        *,
        clock_fn: Callable[[], float] | None = None,
    ):
        self.cfg = cfg or load_config()
        self.logger = logger or setup_logger(
            "jarvis.brain",
            get_path(self.cfg, "logs_dir") / "brain.log",
        )
        self.clock_fn = clock_fn or time.time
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
        use_reasoning_effort: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if use_reasoning_effort and "gpt-oss" in model.lower():
            effort = str((self.cfg.get("brain") or {}).get("groq_reasoning_effort") or "low").strip()
            if effort:
                payload["reasoning_effort"] = effort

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
        error: str | None = None,
    ) -> None:
        err_suffix = f" error={redact_text(str(error))[:160]}" if error else ""
        self.logger.info(
            "Brain call provider=%s model=%s status=%s latency_ms=%d approx_tokens_in=%d approx_tokens_out=%d approx_tokens_total=%d%s",
            provider,
            model or "none",
            status,
            latency_ms,
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
            err_suffix,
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
                error=msg,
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
        deadline_mono: float | None = None,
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
            use_reasoning_effort = True
            for attempt in range(self.max_retries):
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    return BrainResult(
                        ok=False,
                        offline=True,
                        content="",
                        model=None,
                        error=f"Groq deadline reached; last error: {last_error}",
                        attempts=total_attempts,
                        provider="groq",
                        latency_ms=last_latency_ms,
                    )
                total_attempts += 1
                started = time.perf_counter()
                try:
                    post_kwargs: dict[str, Any] = {
                        "api_key": api_key,
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "json_mode": use_json_mode,
                    }
                    if not use_reasoning_effort:
                        post_kwargs["use_reasoning_effort"] = False
                    content = self._post_chat(**post_kwargs)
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
                        error=last_error,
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
                    if exc.code == 400 and use_reasoning_effort and "reasoning_effort" in err_body:
                        use_reasoning_effort = False
                        continue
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
                        error=last_error,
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

    def _load_openrouter_key(self) -> str:
        import os
        val = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if val:
            return val
        env_path = Path.home() / ".config/jarvis/.env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
        return ""

    def _chat_openrouter(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> BrainResult:
        api_key = self._load_openrouter_key()
        if not api_key:
            msg = "OPENROUTER_API_KEY not configured."
            self.logger.info(msg)
            return BrainResult(ok=False, offline=True, content="", model=None, error=msg, provider="openrouter")
        bc = self.cfg.get("brain", {})
        endpoint = str(bc.get("openrouter_endpoint") or OPENROUTER_ENDPOINT)
        model = str(bc.get("openrouter_model") or OPENROUTER_DEFAULT_MODEL)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "http://localhost:8765",
                    "X-Title": "Jarvis",
                },
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            self._log_call_metrics(
                provider="openrouter",
                model=model,
                status="ok",
                latency_ms=ms,
                prompt_tokens=_approx_prompt_tokens(messages),
                completion_tokens=_approx_tokens(content),
            )
            return BrainResult(
                ok=True,
                offline=False,
                content=content,
                model=model,
                attempts=1,
                parsed_json=extract_json_payload(content) if json_mode else None,
                provider="openrouter",
                latency_ms=ms,
            )
        except Exception as exc:
            ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            msg = f"OpenRouter error ({model}): {exc}"
            self.logger.warning(msg)
            self._log_call_metrics(
                provider="openrouter",
                model=model,
                status="error",
                latency_ms=ms,
                prompt_tokens=_approx_prompt_tokens(messages),
                completion_tokens=0,
                error=msg,
            )
            return BrainResult(ok=False, offline=True, content="", model=model, error=msg, attempts=1, provider="openrouter", latency_ms=ms)

    def _chat_ollama(self, messages: list[dict[str, str]], *, json_mode: bool, temperature: float, max_tokens: int) -> BrainResult:
        bcfg = self.cfg.get("brain", {})
        model = str(bcfg.get("ollama_model") or "").strip()
        if not model:
            from jarvis.model_router import select_model
            model = str(select_model(task_type="chat", prefer_local=True, config=self.cfg).get("model") or "qwen3.5:4b")
        url = str(bcfg.get("ollama_endpoint") or "http://127.0.0.1:11434/api/chat")
        timeout = float(bcfg.get("ollama_timeout_seconds", 90.0))
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": str(bcfg.get("ollama_keep_alive", "15m")), "options": {"temperature": float(temperature), "num_predict": int(max_tokens)}}
        if json_mode:
            payload["format"] = "json"
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            raw = str((data.get("message") or {}).get("content") or "")
            content = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if not content:
                raise ValueError("Empty content from Ollama")
            ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            self._log_call_metrics(provider="ollama", model=model, status="ok", latency_ms=ms, prompt_tokens=_approx_prompt_tokens(messages), completion_tokens=_approx_tokens(content))
            return BrainResult(ok=True, offline=False, content=content, model=model, attempts=1, parsed_json=extract_json_payload(content) if json_mode else None, provider="ollama", latency_ms=ms)
        except Exception as exc:
            ms = max(0, int(round((time.perf_counter() - started) * 1000)))
            err_msg = f"Ollama error ({model}): {exc}"
            self._log_call_metrics(provider="ollama", model=model, status="error", latency_ms=ms, prompt_tokens=_approx_prompt_tokens(messages), completion_tokens=0, error=err_msg)
            return BrainResult(ok=False, offline=True, content="", model=None, error=err_msg, attempts=1, provider="ollama", latency_ms=ms)

    def _provider_has_key(self, provider_name: str) -> bool:
        if provider_name == "gemini":
            return bool(load_gemini_api_key(self.cfg, logger=self.logger, create_template=False))
        if provider_name == "openrouter":
            return bool(self._load_openrouter_key())
        if provider_name == "groq":
            return bool(load_groq_api_key(self.cfg, logger=self.logger, create_template=False))
        return False

    def _record_call_and_check_gate(self, provider_name: str, now: float) -> tuple[bool, str | None]:
        today = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
        _, _, caps = _breaker_cfg(self.cfg)
        state = _load_provider_health(self.cfg)
        rec = _normalize_provider_entry(state.get(provider_name), today)
        cap = int(caps.get(provider_name, 0))
        if cap > 0 and rec["calls_today"] >= cap:
            state[provider_name] = rec
            _save_provider_health(self.cfg, state)
            return False, f"{provider_name} skipped: daily cap reached ({rec['calls_today']}/{cap})"
        if rec["cooldown_until_epoch"] > now:
            rem = max(1, int(round(rec["cooldown_until_epoch"] - now)))
            state[provider_name] = rec
            _save_provider_health(self.cfg, state)
            return False, f"{provider_name} skipped: cooling down ({rem}s remaining)"
        if rec["cooldown_until_epoch"] and rec["cooldown_until_epoch"] <= now:
            rec["cooldown_until_epoch"] = 0.0
            rec["cooldown_until_iso"] = None
        rec["calls_today"] += 1
        state[provider_name] = rec
        _save_provider_health(self.cfg, state)
        return True, None

    def _record_provider_outcome(self, provider_name: str, res: BrainResult, now: float) -> None:
        today = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
        threshold, cooldown_s, _ = _breaker_cfg(self.cfg)
        state = _load_provider_health(self.cfg)
        rec = _normalize_provider_entry(state.get(provider_name), today)
        if res.ok:
            rec["consecutive_failures"] = 0
            rec["cooldown_until_epoch"] = 0.0
            rec["cooldown_until_iso"] = None
            rec["last_status"] = "ok"
            rec["last_error"] = None
        else:
            rec["consecutive_failures"] += 1
            rec["last_status"] = "error"
            rec["last_error"] = redact_text(str(res.error or ""))[:200]
            if rec["consecutive_failures"] >= threshold:
                until = now + cooldown_s
                rec["cooldown_until_epoch"] = round(until, 3)
                rec["cooldown_until_iso"] = datetime.fromtimestamp(until, tz=timezone.utc).isoformat()
                self.logger.warning(
                    "Provider %s tripped circuit breaker after %d failures; cooling down for %ds",
                    provider_name,
                    rec["consecutive_failures"],
                    int(cooldown_s),
                )
        state[provider_name] = rec
        _save_provider_health(self.cfg, state)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> BrainResult:
        """Send chat messages across registered providers in configured provider_order."""
        temp = self.default_temperature if temperature is None else temperature
        tokens = self.default_max_tokens if max_tokens is None else max_tokens
        errors: list[str] = []
        tried: list[str] = []
        total_attempts = 0
        bc_root = self.cfg.get("brain", {})
        try:
            deadline_s = float(bc_root.get("turn_deadline_seconds", 60.0))
        except (TypeError, ValueError):
            deadline_s = 60.0
        turn_started = time.monotonic()
        deadline_mono = (turn_started + deadline_s) if deadline_s > 0 else None

        for provider_name in self.provider_order:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                elapsed_ms = int((time.monotonic() - turn_started) * 1000)
                last_err = errors[-1] if errors else "turn deadline reached"
                deadline_msg = f"Turn deadline ({int(deadline_s)}s) exceeded; tried [{', '.join(tried) or 'none'}]; last error: {last_err}"
                self.logger.warning(deadline_msg)
                return BrainResult(
                    ok=False,
                    offline=True,
                    content="",
                    model=None,
                    error=deadline_msg,
                    attempts=total_attempts,
                    provider="local",
                    latency_ms=elapsed_ms,
                )
            if provider_name == "local":
                bc = self.cfg.get("brain", {})
                if bc.get("ollama_enabled") or bc.get("ollama_model"):
                    tried.append("local")
                    lr = self._chat_ollama(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens)
                    if lr.ok:
                        lr.attempts += total_attempts
                        return lr
                    if lr.error:
                        errors.append(lr.error)
                break
            if provider_name not in ("gemini", "groq", "openrouter"):
                continue
            if not self._provider_has_key(provider_name):
                errors.append(f"{provider_name.upper()}_API_KEY not configured.")
                continue

            now = self.clock_fn()
            allowed, skip_reason = self._record_call_and_check_gate(provider_name, now)
            if not allowed:
                self.logger.info("%s; degrading to next provider.", skip_reason)
                if skip_reason:
                    errors.append(skip_reason)
                continue

            tried.append(provider_name)
            if provider_name == "gemini":
                res = self._chat_gemini(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens)
            elif provider_name == "openrouter":
                res = self._chat_openrouter(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens)
            else:
                res = self._chat_groq(messages, json_mode=json_mode, temperature=temp, max_tokens=tokens, deadline_mono=deadline_mono)

            self._record_provider_outcome(provider_name, res, self.clock_fn())
            total_attempts += res.attempts
            if res.ok:
                res.attempts = total_attempts
                return res
            if res.error:
                errors.append(res.error)

        summary = "; ".join(errors) if errors else "no API keys configured"
        offline_msg = f"Running in offline mode (tried [{', '.join(tried) or 'none'}]; {summary})."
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

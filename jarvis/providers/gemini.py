"""Google Gemini REST API provider for Jarvis (Python stdlib only)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import socket
import time
from datetime import datetime, timezone
from typing import Any
import urllib.error
import urllib.request

from jarvis.config import get_path, load_config, setup_logger

GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DROPPED_MODEL_SUFFIXES = ("-image", "-tts", "-preview")
_VERSION_RE = re.compile(r"gemini-(\d+(?:\.\d+)*)")


class GeminiProviderError(RuntimeError):
    """Base error raised by the Gemini provider."""


class GeminiMissingKeyError(GeminiProviderError):
    """Raised when GEMINI_API_KEY is absent or left as placeholder."""


class GeminiHTTPError(GeminiProviderError):
    """Raised when Gemini returns an HTTP error status (e.g. 429 or 5xx)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _load_gemini_key(
    cfg: dict[str, Any],
    *,
    logger: logging.Logger | None = None,
    create_template: bool = True,
) -> str | None:
    from jarvis.brain import load_api_key

    return load_api_key("GEMINI_API_KEY", cfg=cfg, logger=logger, create_template=create_template)


def fetch_gemini_models(
    api_key: str,
    *,
    base_url: str = GEMINI_BASE_URL,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Query the Generative Language /v1beta/models endpoint and return model dicts."""
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "x-goog-api-key": api_key,
            "User-Agent": "Jarvis/1.0 (local-assistant)",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    models = data.get("models") or []
    return [m for m in models if isinstance(m, dict)]


def get_model_cache_path(cfg: dict[str, Any]) -> Path:
    """Return path to cached resolved Gemini model file (~/.config/jarvis/model_cache.json)."""
    resolved = cfg.get("_resolved_paths")
    if isinstance(resolved, dict) and "model_cache" in resolved:
        return Path(resolved["model_cache"])
    raw_custom = cfg.get("paths", {}).get("model_cache")
    if raw_custom:
        return Path(os.path.expanduser(str(raw_custom)))
    return get_path(cfg, "env_file").parent / "model_cache.json"


def load_cached_gemini_model(
    cfg: dict[str, Any],
    *,
    configured_override: str | None = None,
) -> str | None:
    """Return cached healed Gemini model ID from model_cache.json if applicable."""
    cache_path = get_model_cache_path(cfg)
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    model = str(data.get("model") or "").removeprefix("models/").strip()
    if not model:
        return None
    if configured_override:
        clean_override = configured_override.removeprefix("models/").strip()
        if str(data.get("replaced_model") or "").removeprefix("models/").strip() != clean_override:
            return None
    return model


def save_cached_gemini_model(
    cfg: dict[str, Any],
    *,
    resolved_model: str,
    replaced_model: str,
    reason: str,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Persist resolved Gemini model ID atomically to ~/.config/jarvis/model_cache.json."""
    cache_path = get_model_cache_path(cfg)
    payload = {
        "provider": "gemini",
        "model": resolved_model.removeprefix("models/"),
        "replaced_model": replaced_model.removeprefix("models/"),
        "reason": reason,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_path = cache_path.parent / f".{cache_path.name}.{os.getpid()}.tmp"
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(cache_path.parent, 0o700)
        except OSError:
            pass
        data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, cache_path)
        try:
            os.chmod(cache_path, 0o600)
        except OSError:
            pass
        return cache_path
    except OSError as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if logger:
            logger.warning("Could not write Gemini model cache %s: %s", cache_path, exc)
        return None


def _parse_gemini_version(short_name: str) -> tuple[int, ...]:
    lowered = short_name.lower()
    match = _VERSION_RE.search(lowered)
    if not match:
        return (0, 0, 0)
    parts = [int(p) for p in match.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def select_flash_model(
    models: list[dict[str, Any]],
    *,
    preferred: str | None = GEMINI_MODEL,
    exclude: set[str] | None = None,
) -> str | None:
    """Filter generateContent flash models, drop -image/-tts/-preview, and pick highest version."""
    pref_short = preferred.removeprefix("models/") if preferred else ""
    excluded = {e.removeprefix("models/") for e in (exclude or set())}
    candidates: list[tuple[tuple[Any, ...], str]] = []

    for entry in models:
        raw_name = str(entry.get("name") or "")
        short_name = raw_name.removeprefix("models/").strip()
        if not short_name or short_name in excluded:
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        lowered = short_name.lower()
        if "flash" not in lowered:
            continue
        if lowered.endswith(_DROPPED_MODEL_SUFFIXES):
            continue

        ver_tuple = _parse_gemini_version(short_name)
        is_non_lite = 0 if "-lite" in lowered else 1
        is_stable = 0 if ("-exp" in lowered or "experimental" in lowered) else 1
        match = _VERSION_RE.search(lowered)
        is_canonical = 1 if (match and lowered == f"gemini-{match.group(1)}-flash") else 0
        is_preferred = 1 if (pref_short and short_name == pref_short) else 0
        rank_key = (ver_tuple, is_non_lite, is_stable, is_canonical, is_preferred, short_name)
        candidates.append((rank_key, short_name))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _build_generate_payload(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> dict[str, Any]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        text = str(msg.get("content") or "")
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        else:
            gemini_role = "model" if role in ("assistant", "model") else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Respond clearly."}]})

    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    return payload


def _extract_candidate_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini response contained no candidates")
    cand = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = cand.get("finishReason") or "UNKNOWN"
    parts = cand.get("content", {}).get("parts") or []
    if not isinstance(parts, list):
        parts = []

    chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        # Skip thought-only parts (only thought and/or thoughtSignature keys, or native thought=True).
        if set(part.keys()) <= {"thought", "thoughtSignature"}:
            continue
        if part.get("thought") is True:
            continue
        part_text = part.get("text")
        if isinstance(part_text, str) and part_text:
            chunks.append(part_text)

    text = "".join(chunks).strip()
    if finish_reason == "MAX_TOKENS" and text:
        import logging
        logging.getLogger(__name__).warning("Gemini response truncated (finishReason=MAX_TOKENS, chars=%d)", len(text))
    if not text:
        raise ValueError(
            f"Gemini response candidate contained no text (finishReason={finish_reason}, parts={len(parts)})"
        )
    return text


class GeminiProvider:
    """Generative Language REST API client with retry/backoff and model endpoint confirmation."""

    name = "gemini"

    def __init__(self, cfg: dict[str, Any] | None = None, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg or load_config()
        self.logger = logger or setup_logger(
            "jarvis.brain",
            get_path(self.cfg, "logs_dir") / "brain.log",
        )
        brain_cfg = self.cfg.get("brain", {})
        self.base_url = str(brain_cfg.get("gemini_base_url", GEMINI_BASE_URL)).rstrip("/")
        explicit_model = brain_cfg.get("gemini_model")
        self.configured_model = (
            str(explicit_model).removeprefix("models/")
            if explicit_model
            else GEMINI_MODEL
        )
        cached_model = load_cached_gemini_model(
            self.cfg,
            configured_override=str(explicit_model) if explicit_model else None,
        )
        self.model = cached_model or self.configured_model
        self.timeout_seconds = float(
            brain_cfg.get("gemini_timeout_seconds", brain_cfg.get("timeout_seconds", 30))
        )
        self.max_retries = max(1, int(brain_cfg.get("max_retries", 3)))
        self.backoff_base_seconds = float(brain_cfg.get("backoff_base_seconds", 1.5))
        self.confirm_models_on_first_call = bool(brain_cfg.get("gemini_confirm_model", False))
        self._confirmed_model: str | None = cached_model

    def confirm_model(self, api_key: str, *, exclude: set[str] | None = None) -> str:
        """Query /v1beta/models once to verify GEMINI_MODEL exists (or pick active flash)."""
        if self._confirmed_model and self._confirmed_model not in (exclude or set()):
            return self._confirmed_model
        models = fetch_gemini_models(api_key, base_url=self.base_url, timeout=self.timeout_seconds)
        chosen = select_flash_model(models, preferred=self.model, exclude=exclude)
        if not chosen:
            raise GeminiProviderError(f"No generateContent flash model found at {self.base_url}/models")
        self._confirmed_model = chosen
        return chosen

    def _self_heal_on_404(self, api_key: str, *, failed_model: str) -> tuple[str, Path | None, str]:
        """Resolve highest-version generateContent flash model from /v1beta/models and cache it."""
        models = fetch_gemini_models(api_key, base_url=self.base_url, timeout=self.timeout_seconds)
        resolved = select_flash_model(models, preferred=None, exclude={failed_model})
        if not resolved:
            raise GeminiProviderError(
                f"No replacement generateContent flash model found at {self.base_url}/models after 404 on {failed_model}"
            )
        reason = (
            f"HTTP 404 for {failed_model}; selected highest-version generateContent flash model "
            f"excluding -image/-tts/-preview from /v1beta/models"
        )
        cache_path = save_cached_gemini_model(
            self.cfg,
            resolved_model=resolved,
            replaced_model=failed_model,
            reason=reason,
            logger=self.logger,
        )
        self.logger.warning(
            "Gemini model self-healed: resolved model=%s (replaced=%s; cached=%s; reason=%s)",
            resolved,
            failed_model,
            cache_path or "not-written",
            reason,
        )
        return resolved, cache_path, reason

    def _post_generate(
        self,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        url = f"{self.base_url}/models/{model}:generateContent"
        payload = _build_generate_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
                "User-Agent": "Jarvis/1.0 (local-assistant)",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        return _extract_candidate_text(data)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> tuple[str, str, int]:
        """Call Gemini REST API; raise typed errors on missing key or HTTP/network failure."""
        api_key = _load_gemini_key(self.cfg, logger=self.logger, create_template=True)
        if not api_key:
            raise GeminiMissingKeyError("GEMINI_API_KEY not configured in environment or ~/.config/jarvis/.env.")

        active_model = self._confirmed_model or self.model
        if self.confirm_models_on_first_call and not self._confirmed_model:
            try:
                active_model = self.confirm_model(api_key)
            except urllib.error.HTTPError as exc:
                raise GeminiHTTPError(exc.code, f"HTTP {exc.code} querying Gemini /models") from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError) as exc:
                raise GeminiProviderError(f"{type(exc).__name__}: {exc}") from exc

        use_json_mode = json_mode
        attempts = 0
        last_exc: Exception | None = None
        did_self_heal = False

        for attempt in range(self.max_retries):
            attempts += 1
            try:
                text = self._post_generate(
                    api_key,
                    active_model,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=use_json_mode,
                )
                self._confirmed_model = active_model
                return text, active_model, attempts
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except OSError:
                    pass
                msg = f"HTTP {exc.code} from Gemini ({active_model})"
                self.logger.warning("%s: %s", msg, err_body)
                last_exc = GeminiHTTPError(exc.code, msg)

                if exc.code in (401, 403):
                    raise last_exc from exc
                if exc.code == 400 and use_json_mode:
                    use_json_mode = False
                    continue
                if exc.code == 404:
                    if did_self_heal:
                        raise last_exc from exc
                    did_self_heal = True
                    try:
                        resolved_model, _, _ = self._self_heal_on_404(api_key, failed_model=active_model)
                    except GeminiProviderError:
                        raise last_exc from exc
                    except Exception as heal_exc:
                        self.logger.warning("Gemini 404 model discovery failed: %s", heal_exc)
                        raise last_exc from heal_exc

                    attempts += 1
                    try:
                        text = self._post_generate(
                            api_key,
                            resolved_model,
                            messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            json_mode=use_json_mode,
                        )
                        self._confirmed_model = resolved_model
                        self.model = resolved_model
                        return text, resolved_model, attempts
                    except urllib.error.HTTPError as retry_exc:
                        retry_msg = f"HTTP {retry_exc.code} from Gemini ({resolved_model}) on self-heal retry"
                        self.logger.warning("%s; falling through.", retry_msg)
                        raise GeminiHTTPError(retry_exc.code, retry_msg) from retry_exc
                    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError) as retry_exc:
                        retry_msg = f"{type(retry_exc).__name__} on Gemini self-heal retry ({resolved_model}): {retry_exc}"
                        self.logger.warning("%s; falling through.", retry_msg)
                        raise GeminiProviderError(retry_msg) from retry_exc

                # 429/503: fail fast so brain falls through to Groq immediately instead of stalling.
                if exc.code in (429, 503):
                    raise last_exc
                # 5xx: retry with backoff, then raise GeminiHTTPError so brain falls through.
                if attempt + 1 < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = self.backoff_base_seconds * (2**attempt)
                    if retry_after and retry_after.isdigit():
                        delay = min(10.0, max(delay, float(retry_after)))
                    time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError) as exc:
                msg = f"{type(exc).__name__}: {exc}"
                self.logger.warning("Gemini request error (%s, attempt %d): %s", active_model, attempt + 1, msg)
                last_exc = GeminiProviderError(msg)
                # Timeout: don't burn 3×15s retries — fall through to the next provider immediately
                if isinstance(exc, (TimeoutError, socket.timeout)):
                    raise last_exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))

        if isinstance(last_exc, GeminiProviderError):
            raise last_exc
        raise GeminiProviderError(f"Gemini request failed after {attempts} attempts")

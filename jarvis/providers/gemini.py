"""Google Gemini REST API provider for Jarvis (Python stdlib only)."""

from __future__ import annotations

import json
import logging
import socket
import time
from typing import Any
import urllib.error
import urllib.request

from jarvis.config import get_path, load_config, setup_logger

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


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


def select_flash_model(
    models: list[dict[str, Any]],
    *,
    preferred: str = GEMINI_MODEL,
) -> str | None:
    """Confirm `preferred` exists in `models` or pick the best current flash generateContent model."""
    pref_short = preferred.removeprefix("models/")
    usable_flash: list[str] = []
    for entry in models:
        raw_name = str(entry.get("name") or "")
        short_name = raw_name.removeprefix("models/")
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        if short_name == pref_short:
            return short_name
        lowered = short_name.lower()
        if "flash" in lowered and "tts" not in lowered and "image" not in lowered:
            usable_flash.append(short_name)

    if GEMINI_MODEL in usable_flash:
        return GEMINI_MODEL
    for cand in usable_flash:
        if cand.startswith("gemini-2.5-flash"):
            return cand
    return usable_flash[0] if usable_flash else None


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
    parts = candidates[0].get("content", {}).get("parts") or []
    chunks = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
    text = "".join(chunks).strip()
    if not text:
        raise ValueError("Gemini response candidate contained no text")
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
        self.model = str(brain_cfg.get("gemini_model", GEMINI_MODEL)).removeprefix("models/")
        self.timeout_seconds = float(brain_cfg.get("timeout_seconds", 30))
        self.max_retries = max(1, int(brain_cfg.get("max_retries", 3)))
        self.backoff_base_seconds = float(brain_cfg.get("backoff_base_seconds", 1.5))
        self.confirm_models_on_first_call = bool(brain_cfg.get("gemini_confirm_model", False))
        self._confirmed_model: str | None = None

    def confirm_model(self, api_key: str) -> str:
        """Query /v1beta/models once to verify GEMINI_MODEL exists (or pick active flash)."""
        if self._confirmed_model:
            return self._confirmed_model
        models = fetch_gemini_models(api_key, base_url=self.base_url, timeout=self.timeout_seconds)
        chosen = select_flash_model(models, preferred=self.model)
        if not chosen:
            raise GeminiProviderError(f"No generateContent flash model found at {self.base_url}/models")
        self._confirmed_model = chosen
        return chosen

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
        did_refresh_model = False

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
                if exc.code == 404 and not did_refresh_model:
                    did_refresh_model = True
                    try:
                        active_model = self.confirm_model(api_key)
                        continue
                    except Exception:
                        raise last_exc from exc
                if exc.code == 404:
                    raise last_exc from exc

                # 429 or 5xx: retry with backoff, then raise GeminiHTTPError so brain falls through.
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
                if attempt + 1 < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))

        if isinstance(last_exc, GeminiProviderError):
            raise last_exc
        raise GeminiProviderError(f"Gemini request failed after {attempts} attempts")

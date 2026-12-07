"""Free keyless weather lookup skill ported from jarvis-x code/reply/tools/weather.py."""

from __future__ import annotations

import json
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from jarvis.safety import assert_not_stopped

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    95: "Thunderstorm",
}


def _default_get_json(url: str, timeout: int = 10) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis-Weather/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_weather(
    city: str | None = None,
    cfg: dict[str, Any] | None = None,
    *,
    get_json_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Fetch current weather for `city` using the free keyless Open-Meteo API."""
    if cfg is not None:
        assert_not_stopped(cfg, "get_weather")

    default_city = str((cfg or {}).get("weather", {}).get("city", "Cairo") or "Cairo")
    target_city = (city or "").strip() or default_city
    fetcher = get_json_fn or _default_get_json

    try:
        geo_qs = urllib.parse.urlencode({"name": target_city, "count": 1, "language": "en", "format": "json"})
        geo_data = fetcher(f"{GEOCODE_URL}?{geo_qs}")
        if not isinstance(geo_data, dict):
            return {"error": f"weather geocoding returned invalid data: {type(geo_data).__name__}"}
        results = geo_data.get("results") or []
        if not results or not isinstance(results[0], dict):
            return {"error": f"city not found: {target_city}"}

        loc = results[0]
        lat = loc["latitude"]
        lon = loc["longitude"]
        resolved_name = str(loc.get("name") or target_city)

        fc_qs = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            }
        )
        fc_data = fetcher(f"{FORECAST_URL}?{fc_qs}")
        if not isinstance(fc_data, dict):
            return {"error": f"weather forecast returned invalid data: {type(fc_data).__name__}"}
        if "error" in fc_data and fc_data.get("error"):
            return {"error": f"weather backend error: {fc_data.get('reason') or fc_data['error']}"}

        current = fc_data.get("current")
        if not isinstance(current, dict):
            return {"error": "weather forecast missing current observations"}

        code = int(current.get("weather_code", -1)) if current.get("weather_code") is not None else -1
        return {
            "city": resolved_name,
            "country": loc.get("country"),
            "temp_c": current.get("temperature_2m"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "wind_kmh": current.get("wind_speed_10m"),
            "condition": _WMO_CODES.get(code, f"WMO code {code}" if code >= 0 else "Unknown"),
            "source": "open-meteo",
        }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return {"error": f"weather backend unavailable: {exc}"}
    except Exception as exc:
        return {"error": f"weather lookup failed: {exc}"}


def tool_get_weather(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """ToolRegistry handler for `get_weather`."""
    raw_city = args.get("city")
    city = str(raw_city).strip() if raw_city is not None else None
    return fetch_weather(city, cfg)

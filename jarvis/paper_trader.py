"""Paper-only trading bot for Jarvis.

===========================================================================
HARD SAFETY LIMITS (NEVER MODIFY OR BYPASS):
- NO real broker APIs are imported, configured, or called.
- NO real orders are ever placed.
- NO trading API keys, broker credentials, or accounts are ever used.
- ALL balances, shares, and trades are 100% simulated ("paper only") in local
  data/paper_portfolio.json and data/paper_trades.csv.
===========================================================================
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from jarvis.config import ensure_runtime_dirs, get_path, load_config, setup_logger

TRADE_CSV_HEADERS = [
    "timestamp",
    "symbol",
    "side",
    "shares",
    "price",
    "total_value",
    "cash_after",
    "short_sma",
    "long_sma",
    "reason",
]


def assert_paper_only_limits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Enforce hard paper-only limits from config and code invariants."""
    pt_cfg = cfg.get("paper_trader", {})
    if pt_cfg.get("paper_only") is not True:
        raise RuntimeError("HARD LIMIT VIOLATION: paper_trader.paper_only must be true.")
    if pt_cfg.get("allow_real_orders") is not False:
        raise RuntimeError("HARD LIMIT VIOLATION: paper_trader.allow_real_orders must be false.")
    if pt_cfg.get("allow_real_broker_apis") is not False:
        raise RuntimeError("HARD LIMIT VIOLATION: paper_trader.allow_real_broker_apis must be false.")
    if pt_cfg.get("require_no_api_keys") is not True:
        raise RuntimeError("HARD LIMIT VIOLATION: paper_trader.require_no_api_keys must be true.")
    return pt_cfg


def load_portfolio(portfolio_path: Path, starting_cash: float = 10000.0) -> dict[str, Any]:
    """Load or initialize the pretend portfolio in data/paper_portfolio.json."""
    if portfolio_path.is_file():
        try:
            data = json.loads(portfolio_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "cash" in data and "positions" in data:
                return data
        except (OSError, json.JSONDecodeError):
            pass

    portfolio = {
        "paper_only": True,
        "starting_cash": round(float(starting_cash), 2),
        "cash": round(float(starting_cash), 2),
        "positions": {},
        "last_prices": {},
        "last_run_at": None,
        "total_trades": 0,
    }
    save_portfolio(portfolio_path, portfolio)
    return portfolio


def save_portfolio(portfolio_path: Path, portfolio: dict[str, Any]) -> None:
    """Atomically write data/paper_portfolio.json."""
    portfolio_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = portfolio_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(portfolio, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, portfolio_path)


def append_trade_csv(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a single pretend trade row to data/paper_trades.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRADE_CSV_HEADERS)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in TRADE_CSV_HEADERS})


def fetch_daily_closes(symbol: str, pt_cfg: dict[str, Any], logger: logging.Logger) -> list[float]:
    """Download keyless public daily closing prices for one symbol (Yahoo Finance chart JSON)."""
    template = str(
        pt_cfg.get(
            "yahoo_url_template",
            "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=3mo&interval=1d",
        )
    )
    timeout = float(pt_cfg.get("request_timeout_seconds", 15))
    encoded_symbol = urllib.parse.quote(symbol.strip(), safe="")
    url = template.format(symbol=encoded_symbol)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Jarvis/1.0 (paper-trader-edu)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Price fetch failed for %s (offline or network error): %s", symbol, exc)
        return []

    if raw.lstrip().startswith("<"):
        logger.warning("Price endpoint returned HTML instead of JSON for %s; skipping.", symbol)
        return []

    try:
        data = json.loads(raw)
        result = (data.get("chart") or {}).get("result") or []
        if not result:
            logger.warning("No chart result for %s", symbol)
            return []
        quote = ((result[0].get("indicators") or {}).get("quote") or [{}])[0]
        raw_closes = quote.get("close") or []
    except (json.JSONDecodeError, TypeError, IndexError) as exc:
        logger.warning("Invalid price JSON for %s: %s", symbol, exc)
        return []

    closes: list[float] = []
    for val in raw_closes:
        if val is None:
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num) and num > 0:
            closes.append(num)
    return closes


def evaluate_sma_signal(
    closes: list[float],
    *,
    short_window: int,
    long_window: int,
) -> dict[str, Any]:
    """Compute moving-average crossover signal from historical daily closes."""
    if len(closes) < long_window:
        return {"signal": "HOLD", "reason": f"Insufficient history ({len(closes)} < {long_window})"}

    short_sma = sum(closes[-short_window:]) / short_window
    long_sma = sum(closes[-long_window:]) / long_window
    latest_price = closes[-1]

    if short_sma > long_sma:
        signal = "BUY"
        reason = f"SMA{short_window} ({short_sma:.2f}) > SMA{long_window} ({long_sma:.2f})"
    elif short_sma < long_sma:
        signal = "SELL"
        reason = f"SMA{short_window} ({short_sma:.2f}) < SMA{long_window} ({long_sma:.2f})"
    else:
        signal = "HOLD"
        reason = f"SMA{short_window} == SMA{long_window} ({short_sma:.2f})"

    return {
        "signal": signal,
        "price": round(latest_price, 4),
        "short_sma": round(short_sma, 4),
        "long_sma": round(long_sma, 4),
        "reason": reason,
    }


def _portfolio_equity(portfolio: dict[str, Any]) -> float:
    cash = float(portfolio.get("cash", 0.0))
    positions = portfolio.get("positions", {})
    last_prices = portfolio.get("last_prices", {})
    holdings_val = 0.0
    for sym, pos in positions.items():
        shares = float(pos.get("shares", 0.0))
        price = float(last_prices.get(sym, pos.get("avg_cost", 0.0)))
        holdings_val += shares * price
    return round(cash + holdings_val, 2)


def run_paper_trader(
    cfg: dict[str, Any] | None = None,
    *,
    price_fetcher: Any = None,
) -> dict[str, Any]:
    """Execute one paper-only SMA crossover cycle on the configured watchlist."""
    config = cfg or load_config()
    pt_cfg = assert_paper_only_limits(config)
    ensure_runtime_dirs(config)
    logger = setup_logger("jarvis.paper_trader", get_path(config, "logs_dir") / "paper_trader.log")

    data_dir = get_path(config, "data_dir")
    portfolio_path = data_dir / "paper_portfolio.json"
    trades_csv_path = data_dir / "paper_trades.csv"

    starting_cash = float(pt_cfg.get("starting_cash", 10000.0))
    short_window = max(2, int(pt_cfg.get("short_window", 5)))
    long_window = max(short_window + 1, int(pt_cfg.get("long_window", 20)))
    max_pos_pct = min(0.5, max(0.01, float(pt_cfg.get("max_position_pct", 0.25))))
    watchlist = [str(s).strip() for s in pt_cfg.get("watchlist", ["SPY", "AAPL", "MSFT"]) if str(s).strip()]

    portfolio = load_portfolio(portfolio_path, starting_cash=starting_cash)
    fetcher = price_fetcher or fetch_daily_closes
    trades_executed: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for symbol in watchlist:
        closes = fetcher(symbol, pt_cfg, logger)
        if not closes:
            continue

        latest_price = round(float(closes[-1]), 4)
        portfolio.setdefault("last_prices", {})[symbol] = latest_price

        decision = evaluate_sma_signal(closes, short_window=short_window, long_window=long_window)
        sig = decision["signal"]
        positions = portfolio.setdefault("positions", {})
        held_shares = float(positions.get(symbol, {}).get("shares", 0.0))

        if sig == "BUY" and held_shares <= 0.0:
            # Never exceed available fake cash; cap position size at max_pos_pct of total equity.
            total_eq = _portfolio_equity(portfolio)
            target_budget = min(float(portfolio["cash"]), total_eq * max_pos_pct)
            shares = round(target_budget / latest_price, 4)
            cost = round(shares * latest_price, 2)
            if shares > 0.0 and cost > 0.0 and cost <= float(portfolio["cash"]):
                portfolio["cash"] = round(float(portfolio["cash"]) - cost, 2)
                positions[symbol] = {"shares": shares, "avg_cost": latest_price}
                portfolio["total_trades"] = int(portfolio.get("total_trades", 0)) + 1
                trade_row = {
                    "timestamp": now_iso,
                    "symbol": symbol,
                    "side": "PAPER_BUY",
                    "shares": shares,
                    "price": latest_price,
                    "total_value": cost,
                    "cash_after": portfolio["cash"],
                    "short_sma": decision["short_sma"],
                    "long_sma": decision["long_sma"],
                    "reason": decision["reason"],
                }
                append_trade_csv(trades_csv_path, trade_row)
                trades_executed.append(trade_row)
                logger.info("PAPER_BUY %s: %.4f @ %.2f (cash=%.2f)", symbol, shares, latest_price, portfolio["cash"])

        elif sig == "SELL" and held_shares > 0.0:
            proceeds = round(held_shares * latest_price, 2)
            portfolio["cash"] = round(float(portfolio["cash"]) + proceeds, 2)
            positions.pop(symbol, None)
            portfolio["total_trades"] = int(portfolio.get("total_trades", 0)) + 1
            trade_row = {
                "timestamp": now_iso,
                "symbol": symbol,
                "side": "PAPER_SELL",
                "shares": held_shares,
                "price": latest_price,
                "total_value": proceeds,
                "cash_after": portfolio["cash"],
                "short_sma": decision["short_sma"],
                "long_sma": decision["long_sma"],
                "reason": decision["reason"],
            }
            append_trade_csv(trades_csv_path, trade_row)
            trades_executed.append(trade_row)
            logger.info("PAPER_SELL %s: %.4f @ %.2f (cash=%.2f)", symbol, held_shares, latest_price, portfolio["cash"])

    portfolio["paper_only"] = True
    portfolio["last_run_at"] = now_iso
    save_portfolio(portfolio_path, portfolio)

    return {
        "paper_only": True,
        "watchlist": watchlist,
        "trades_executed": len(trades_executed),
        "cash": portfolio["cash"],
        "equity": _portfolio_equity(portfolio),
        "positions": portfolio["positions"],
    }


def get_digest_summary(cfg: dict[str, Any] | None = None) -> str:
    """Return a single-paragraph paper trading summary for logs/digest-YYYYMMDD.txt."""
    config = cfg or load_config()
    pt_cfg = assert_paper_only_limits(config)
    data_dir = get_path(config, "data_dir")
    portfolio_path = data_dir / "paper_portfolio.json"
    trades_csv_path = data_dir / "paper_trades.csv"

    starting_cash = float(pt_cfg.get("starting_cash", 10000.0))
    portfolio = load_portfolio(portfolio_path, starting_cash=starting_cash)
    cash = float(portfolio.get("cash", starting_cash))
    equity = _portfolio_equity(portfolio)
    pnl = round(equity - starting_cash, 2)
    pnl_sign = "+" if pnl >= 0 else ""

    positions = portfolio.get("positions", {})
    pos_text = (
        ", ".join(f"{sym} ({pos.get('shares')} sh)" for sym, pos in sorted(positions.items()))
        if positions
        else "no open positions"
    )

    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    todays_trades = 0
    if trades_csv_path.is_file():
        with trades_csv_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("timestamp", "")).startswith(today_prefix):
                    todays_trades += 1

    watchlist_str = ", ".join(pt_cfg.get("watchlist", []))
    return (
        f"Paper-only portfolio (simulated money, zero real orders) tracks [{watchlist_str}] "
        f"using a {pt_cfg.get('short_window', 5)}/{pt_cfg.get('long_window', 20)}-day SMA crossover strategy. "
        f"Current equity is ${equity:,.2f} (fake cash ${cash:,.2f}, P&L {pnl_sign}${pnl:,.2f} vs "
        f"${starting_cash:,.2f} start), holding {pos_text}, with {todays_trades} pretend trade(s) "
        f"logged today and {int(portfolio.get('total_trades', 0))} total simulated trades."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis paper-only SMA crossover trading bot.")
    parser.add_argument("--summary", action="store_true", help="Print one-paragraph digest summary without trading.")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.summary:
        print(get_digest_summary(cfg))
        return 0

    result = run_paper_trader(cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

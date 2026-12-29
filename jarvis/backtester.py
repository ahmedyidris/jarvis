"""Walk-forward daily backtester with disk caching, costs, and slippage.

Paper-only research tool. No broker connections, no API keys, no real money.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import urllib.request

from jarvis.config import get_path, load_config

CACHE_DIR_NAME = "backtest_cache"


def _fetch_yahoo_daily(symbol: str, cache_dir: Path, range_str: str = "2y") -> list[float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{symbol}_{range_str}.json"
    if cache_file.is_file():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) > 60:
            return [float(x) for x in data]

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range_str}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "JarvisBacktester/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    closes_raw = raw["chart"]["result"][0]["indicators"]["quote"][0]["close"]
    closes = [float(c) for c in closes_raw if c is not None and float(c) > 0]
    cache_file.write_text(json.dumps(closes), encoding="utf-8")
    return closes


def _metrics_from_equity(equity: list[float], trades: int) -> dict[str, Any]:
    if len(equity) < 2:
        return {"total_return_pct": 0.0, "max_drawdown_pct": 0.0, "trades": trades}
    total_ret = (equity[-1] / equity[0] - 1.0) * 100.0
    peak = equity[0]
    max_dd = 0.0
    for v in equity:
        if v > peak:
            peak = v
        dd = (peak - v) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    return {
        "total_return_pct": round(total_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "trades": trades,
    }


def _sim_single_series(
    closes: list[float],
    signals: list[int],
    cost_rate: float,
) -> tuple[list[float], int]:
    """signals[i] in {0, 1} is target position for day i -> i+1 return."""
    eq = [1.0]
    pos = 0
    trades = 0
    for i in range(len(closes) - 1):
        target = signals[i]
        step_cost = 0.0
        if target != pos:
            step_cost = cost_rate
            trades += 1
            pos = target
        ret = (closes[i + 1] / closes[i] - 1.0) * pos - step_cost
        eq.append(eq[-1] * (1.0 + ret))
    return eq, trades


def _momentum_signals(closes: list[float], lookback: int) -> list[int]:
    return [1 if (i >= lookback and closes[i] > closes[i - lookback]) else 0 for i in range(len(closes))]


def _mean_rev_signals(closes: list[float], window: int, k: float) -> list[int]:
    sig: list[int] = []
    pos = 0
    for i in range(len(closes)):
        if i < window:
            sig.append(0)
            continue
        w = closes[i - window : i]
        mean = sum(w) / window
        std = math.sqrt(sum((x - mean) ** 2 for x in w) / window) or 1e-9
        if closes[i] < mean - k * std:
            pos = 1
        elif closes[i] >= mean:
            pos = 0
        sig.append(pos)
    return sig


def _breakout_signals(closes: list[float], n: int) -> list[int]:
    sig: list[int] = []
    pos = 0
    for i in range(len(closes)):
        if i < n:
            sig.append(0)
            continue
        prev = closes[i - n : i]
        if closes[i] > max(prev):
            pos = 1
        elif closes[i] < min(prev[-(n // 2 or 1) :]):
            pos = 0
        sig.append(pos)
    return sig


def _walk_forward(
    closes: list[float],
    strategy: str,
    cost_rate: float,
    train_len: int = 120,
    test_len: int = 60,
) -> dict[str, Any]:
    param_grid: dict[str, list[Any]] = {
        "momentum": [10, 20, 40, 60],
        "mean_reversion": [(15, 1.0), (20, 1.5), (20, 2.0)],
        "breakout": [10, 20, 30],
    }

    def gen_sig(series: list[float], p: Any) -> list[int]:
        if strategy == "momentum":
            return _momentum_signals(series, int(p))
        if strategy == "mean_reversion":
            return _mean_rev_signals(series, int(p[0]), float(p[1]))
        return _breakout_signals(series, int(p))

    oos_eq = [1.0]
    total_trades = 0
    idx = train_len
    while idx + test_len <= len(closes):
        train = closes[idx - train_len : idx]
        best_p = param_grid[strategy][0]
        best_ret = -1e9
        for p in param_grid[strategy]:
            eq_t, _ = _sim_single_series(train, gen_sig(train, p), cost_rate)
            if eq_t[-1] > best_ret:
                best_ret = eq_t[-1]
                best_p = p

        # Test window using parameter chosen strictly on preceding train window
        window_for_sig = closes[idx - train_len : idx + test_len]
        full_sig = gen_sig(window_for_sig, best_p)
        test_closes = closes[idx : idx + test_len]
        test_sig = full_sig[train_len:]
        eq_s, tr_s = _sim_single_series(test_closes, test_sig, cost_rate)
        total_trades += tr_s
        base = oos_eq[-1]
        for v in eq_s[1:]:
            oos_eq.append(base * v)
        idx += test_len

    return _metrics_from_equity(oos_eq, total_trades)


def run_backtest(
    symbols: list[str] | None = None,
    cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    cfg = load_config()
    data_dir = get_path(cfg, "data_dir")
    cache_dir = data_dir / CACHE_DIR_NAME
    syms = symbols or ["SPY", "AAPL", "MSFT"]
    cost_rate = (cost_bps + slippage_bps) / 10000.0

    results: dict[str, list[dict[str, Any]]] = {
        "momentum": [],
        "mean_reversion": [],
        "breakout": [],
        "buy_and_hold": [],
    }
    for sym in syms:
        closes = _fetch_yahoo_daily(sym, cache_dir, range_str="2y")
        for s in ("momentum", "mean_reversion", "breakout"):
            results[s].append(_walk_forward(closes, s, cost_rate))
        bh_sig = [1] * len(closes[120:])
        bh_eq, bh_tr = _sim_single_series(closes[120:], bh_sig, cost_rate)
        results["buy_and_hold"].append(_metrics_from_equity(bh_eq, bh_tr))

    summary_rows: list[dict[str, Any]] = []
    for s in ("momentum", "mean_reversion", "breakout", "buy_and_hold"):
        rows = results[s]
        summary_rows.append(
            {
                "strategy": s,
                "total_return_pct": round(sum(r["total_return_pct"] for r in rows) / len(rows), 2),
                "max_drawdown_pct": round(sum(r["max_drawdown_pct"] for r in rows) / len(rows), 2),
                "trades": sum(r["trades"] for r in rows),
            }
        )

    candidates = [r for r in summary_rows if r["strategy"] != "buy_and_hold"]
    best = max(candidates, key=lambda r: r["total_return_pct"])
    bh = next(r for r in summary_rows if r["strategy"] == "buy_and_hold")
    payload = {
        "symbols": syms,
        "cost_bps": cost_bps,
        "slippage_bps": slippage_bps,
        "rows": summary_rows,
        "best_strategy": best["strategy"],
        "beats_buy_and_hold": best["total_return_pct"] > bh["total_return_pct"],
    }
    out_file = data_dir / "best_strategy.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_backtest()
    print(f"Symbols: {', '.join(res['symbols'])} | Costs: {res['cost_bps']}bps + {res['slippage_bps']}bps slippage/side")
    print(f"{'Strategy':<16} {'Return %':>10} {'Max DD %':>10} {'Trades':>8}")
    print("-" * 48)
    for r in res["rows"]:
        print(f"{r['strategy']:<16} {r['total_return_pct']:>9.2f}% {r['max_drawdown_pct']:>9.2f}% {r['trades']:>8}")
    print("-" * 48)
    print(f"Best active: {res['best_strategy']} | Beats buy-and-hold: {res['beats_buy_and_hold']}")

# Python Gold Price Estimation & Nowcasting Model Reference Notes

Reference design notes for a Python short-horizon gold (`XAU/USD`) estimation and nowcasting pipeline grounded in multi-horizon validation and conservative uncertainty reporting.

## Scope & Research Disclaimer

- **Non-Commercial Research Context**: Documented strictly as an analytical/nowcasting research architecture (e.g., standalone educational quantitative prototypes or companion wellness/budget context), not live trading or automated financial execution.
- **Jarvis Safety Alignment**: Automated financial execution (`spend_money` / live orders) remains strictly outside autonomous execution in `jarvis/approvals.py` and `jarvis/executors.py`.

## Feature Space (`80+` Internal & External Features)

A nowcasting dataset combines **internal series derivatives** with **external macro/market series**, aligned strictly to known timestamps at prediction time (zero lookahead):

1. **Internal Price & Microstructure Features**:
   - Multi-window log returns (`5m`, `15m`, `30m`, `60m`, `4h`, `1d`)
   - Exponential/simple moving-average spreads and z-scores
   - Realized volatility estimators (rolling std, Parkinson / Garman-Klass high-low range ratios, ATR ratios)
   - Momentum, RSI/stochastic oscillators, candle body/wick asymmetry, and return skewness
2. **External Market & Macro Cross-Assets**:
   - US Dollar Index (`DXY`) and major FX spot returns (`EUR/USD`, `USD/JPY`)
   - Sovereign yields & curve slopes (2Y/10Y nominal yields, TIPS real-yield proxies, breakeven inflation differentials)
   - Cross-commodities (`XAG` gold/silver ratio, WTI/Brent energy proxies) and equity/volatility regime indices (`VIX`, `S&P 500` futures)
3. **Calendar & Session Context**:
   - London fix, COMEX/NYMEX open/close overlap windows, day-of-week, and scheduled macro-release proximity flags
   - Lagged rolling cross-correlations (`DXY` vs. `XAU`) and regime-volatility interaction terms

## Refresh Cadence & Walk-Forward Evaluation

- **Refresh Cadence**: 15-minute bar ingestion and feature recomputation (`900s` cycle) for near-real-time nowcasting snapshots.
- **Walk-Forward Backtesting**:
  - Train only on strictly historical rolling or expanding windows before each forecast cut-off.
  - Fit scalers, imputers, and feature selectors solely within each training fold to prevent subtle data leakage.
- **Horizon Trade-Off (`15m` vs. `60m` Caveats)**:
  - **15-minute horizon**: Dominated by intraday microstructure noise, bid-ask bounce, and headline spikes; raw directional accuracy (`hit rate`) tends to hover near random-walk baselines once transaction costs are considered.
  - **60-minute horizon**: Captures smoother macro/dollar drift and post-open follow-through with cleaner signal-to-noise ratios, though regime breaks (central-bank surprises, illiquidity gaps) still invalidate point forecasts.

## Uncertainty Bands & Failure Modes

- Report calibrated **prediction intervals / uncertainty bands** (e.g., conformal prediction residuals or quantile regressors for 10th/50th/90th percentiles) alongside every point nowcast rather than bare directional labels.
- Track feed staleness (`age_seconds` per external macro series); widen uncertainty bands or mark the nowcast degraded whenever any upstream feed exceeds its freshness threshold.
- Treat historical out-of-sample walk-forward metrics as upper bounds before real-world latency, spread widening, and macro regime shifts.

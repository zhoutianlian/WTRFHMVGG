# Backtest Plan (robust, no future data)

## 1) Walk-forward protocol
- Decision cadence: 30 minutes
- Retrain cadence: every 30 days
- Training lookback: `train_lookback_days` (default 365 days; set to 0 for all history)
- Embargo/purge: exclude last horizon from training (so label windows don't cross the as-of boundary)

For each refit at time T:
1. train model using data in [T-train_lookback_days, T-horizon] (or full history if train_lookback_days=0)
2. predict signals for interval [T, T+30D)
3. repeat

## 2) Trading rule
At each decision close time t:
- observe features ≤ t
- compute `pos(t)` (long-only)
- execute at close P_t
- hold until t + horizon
- realized PnL = pos(t) * log(P_{t+h}/P_t) - cost(|Δpos|)

## 3) Costs
- fee_bps + slippage_bps per unit turnover
- optional: increase slippage in high-stress regimes (future improvement)

## 4) Metrics
- PnL (log equity), annualized Sharpe on daily PnL
- max drawdown
- average position and turnover
- regime-conditional performance:
  - by discrete market status
  - by liquidation stress buckets (z_logTotalP)
  - by difference kind

## 5) Robustness checks
- missing liquidation data blocks (simulate)
- shock days (top 0.1% stress)
- drift: compare feature distributions month-to-month

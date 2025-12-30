# Model 1 — Code Design (Implementation Blueprint)

This file describes the intended structure and responsibilities of the reference implementation contained in:

- `btc_model1_policy.py`
- `run_backtest_model1.py`
- `run_tuning_model1.py`

The design is optimized for:
- strict no-lookahead
- easy auditing ("as-of" tables)
- low churn and cost-aware decisions
- simple extension points (new features, new overlays, improved cost model)

---

## 1) Main components

### 1.1 Feature pipeline
**Entry point:** `make_decision_bars(df_raw, FeatureConfig)`

Responsibilities:
- parse timestamps (UTC)
- sort, deduplicate
- select a 30m decision grid using either:
  - `decision_rule="minute"` with minutes `{0,30}` (default)
  - `decision_rule="every_n"` (e.g., every 3rd 10m bar)

Downstream features:
- `add_episode_route_features(df)`
- `add_age_bucket(df, FeatureConfig)`
- `add_liquidation_transforms(df)` (logTotalP, dom, force_dir)
- `add_hmm_confidence(df)` (derive hmm_state_conf if posterior columns exist)
- `compute_forward_return(df, horizon_bars)`

### 1.2 Policy table (rolling stats + shrinkage)
**Class:** `PolicyTable(TableConfig)`

Key methods:
- `fit(df_train, as_of)`:
  - compute exponential decay weights
  - compute weighted sufficient stats for each hierarchy level
  - shrink means/variances through the hierarchy
  - fit intensity overlay (TotalP quantile bins) if available
- `predict_distribution(row)`:
  - lookup deepest available estimate with robust fallback order
  - apply intensity overlay adjustment
  - apply posterior mixing if configured

Storage:
- `levels[level_name][key] -> GroupStats`
- `totalp_edges` and `intensity_mu_delta` overlay dictionaries

### 1.3 Position decision (cost-aware)
**Class:** `PositionPolicy(PolicyConfig, BacktestCostConfig)`

Method:
- `choose_action(mu, var, hmm_state, kind, current_pos, ...)`:
  - enforce super hot/cold bands by restricting action set
  - apply cooldown rule (unless forced)
  - maximize utility:
    \[
    U(a) = a\mu - 0.5\gamma a^2 v - c|a-p| - \eta (a-p)^2
    \]
  - apply no-trade thresholds (`min_trade`, `u_min`)
  - cap max trade per bar

### 1.4 Walk-forward backtest
**Function:** `run_walkforward_backtest(df_raw, Model1Config, refit_freq, cost_cfg)`

Responsibilities:
- build decision bars + features
- compute label `fwd_return`
- generate refit schedule (e.g., daily)
- for each refit:
  - build training slice `[T-lookback, T-horizon]`
  - fit `PolicyTable`
  - run policy on segment `[T, T_next)`
- compute:
  - executed trades and costs
  - per bar pnl and equity curve
  - tape dataset (per timestamp)

Outputs:
- `bt_df`: trade tape / equity curve dataset
- `summary`: metrics dict from `summarize_backtest`

### 1.5 Metrics
- `summarize_backtest(bt_df, bar_minutes)`:
  - Sharpe (24/7 annualization)
  - total return
  - max drawdown
  - turnover, trades/day
  - average position, total costs

---

## 2) Parameter tuning design

**Function:** `tune_parameters(...)`

Method:
- create walk-forward splits on decision times:
  - train_days / test_days / step_days
- for each parameter set in grid:
  - for each cost scenario:
    - for each fold:
      - run walk-forward backtest up to fold end
      - score only test segment
  - objective = min(scenario_sharpes) (robust)
- return results DataFrame sorted by objective

Config overrides:
- use dotted keys in grid:
  - `table.lookback_days`, `policy.gamma_risk`, `table.conf_lo`, etc.

---

## 3) Extension points (where you will likely add complexity)

### 3.1 Add dominance and RPN overlays
The reference code includes `dom`, `rpn_centered`, `force_dir` transforms.
You can add a second overlay similar to TotalP:
- bin `dom` into low/med/high
- compute `Δμ(S,K,dom_bin)` and apply at inference

### 3.2 Replace cost model with a microstructure-aware model
Current backtest cost model:
- linear one-way bps * |Δposition|

Upgrade ideas:
- slippage depends on `logTotalP` (cascades = worse liquidity)
- different maker/taker assumptions
- apply an impact curve based on notional and depth

### 3.3 Add a “state-shift risk” proxy
Use:
- posterior entropy
- confidence drops
- rapid state flipping

to:
- raise `u_min_bps`
- increase cooldown
- shrink to shallower levels

### 3.4 Store table artifacts
`PolicyTable.to_json()` provides a light audit dump.
For production:
- store full tables using parquet/pickle
- include `as_of`, train window, config hash

---

## 4) I/O and required columns

### 4.1 Minimal columns
- `time`, `price`, `hmm_state`, `kind`

### 4.2 Optional columns the model will use if present
- `TotalP_eff`, `NetP_eff`, `RPN`
- `hmm_state_conf` or `p_state_1..p_state_5`

---

## 5) Output dataset contract (per timestamp)
The backtest outputs a tape including:
- `executed_trade`, `position`
- `target_position`, `trade_delta`
- `fees`, `slippage_cost`, `total_cost`
- `pnl`, `equity`
- `mu`, `var`, `level_used` (debugging)
- `hmm_state`, `kind`, `route_signature`, `age_bucket` (debugging)

This is designed for production parity and post-mortem debugging.

---

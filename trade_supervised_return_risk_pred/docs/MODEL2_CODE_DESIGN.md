# Model 2 — Code Design (Supervised Return+Risk → Mean-Variance Sizing)

This document describes the structure and responsibilities of the reference implementation in:

- `btc_model2_supervised.py`
- `run_backtest_model2.py`
- `run_tuning_model2.py`

The design is intended to be:
- **no-lookahead**
- **walk-forward / online**
- **production-friendly** (fast enough to refit daily)
- **auditable** (as-of metadata + stable schema)

---

## 1) Main pipeline stages

### Stage A — Decision bars
**Function:** `make_decision_bars(df_raw, FeatureConfig)`

Purpose:
- parse and sort timestamps (UTC)
- deduplicate bar closes
- select a 30m decision grid:
  - by minute `{0,30}` (default), or
  - by every-N downsample

This is the “live decision schedule.”

---

### Stage B — Feature engineering
**Function:** `make_supervised_dataset(df_dec, Model2Config)`

Adds:

**Route/persistence**
- `episode_id`, `age_in_state`
- `prev_diff_state`, `prev2_diff_state`
- `situation`, `route_signature`
- `age_bucket`

**Liquidations** (optional)
- `logTotalP`, `dom`, `force_dir`, `rpn_centered`

**Posterior** (optional)
- `hmm_state_conf`, `posterior_entropy`

**Difference** (optional)
- `x_abs`, `x_pos`, `x_neg`

**Price action**
- `logp`, `ret_30m`
- `mom_*`, `vol_*`

**Label**
- `y` = next 30m simple return (shifted)

No feature uses future information.

---

### Stage C — Feature schema for ML
**Function:** `build_feature_columns(df, TrainingConfig) -> (numeric_cols, categorical_cols)`

- numeric: momentum/vol, liquidation transforms, x, posterior probs
- categorical: hmm_state, kind, age_bucket, situation, route_signature

Used by `ColumnTransformer`:
- numeric -> `StandardScaler`
- categorical -> `OneHotEncoder(handle_unknown="ignore")`

---

### Stage D — Supervised forecasting (mean + risk)
**Class:** `SupervisedForecaster`

- `fit(df_train, as_of)`
  - sample weights (exponential decay)
  - mean model fit on `y`
  - cross-fitting (TimeSeriesSplit) to build OOF residuals
  - risk model fit on `log(resid^2 + eps)`
  - risk calibration (median residual² vs median predicted var)

- `predict(df_feat)`
  - returns columns `mu` and `var`

This class is instantiated per refit time and discarded (stateless).

---

### Stage E — Sizing and execution
**Class:** `MeanVariancePolicy`

- `target_position(row, mu, var)`
  - mean-variance sizing
  - optional VaR cap (Gaussian approximation)
  - enforce super hot/cold hard bands

- `execute_trade(mu, current_pos, target_pos, cooldown_left, force)`
  - min_trade
  - expected-benefit threshold (`u_min_bps`) vs cost
  - max_trade_per_bar
  - cooldown handling
  - optional bucket snapping

---

### Stage F — Walk-forward backtest
**Function:** `run_walkforward_backtest(df_raw, cfg, cost_cfg)`

Loop:
- build decision dataset
- build refit schedule
- for each refit time:
  - train window `[T-lookback, T-horizon]`
  - fit `SupervisedForecaster`
  - predict `mu,var` on segment `[T, T_next)`
  - apply sizing + execution
  - compute pnl and equity with costs

Outputs:
- `bt_df`: per-timestamp trade tape
- `summary`: Sharpe, drawdown, turnover, trades/day, etc.

---

## 2) Parameter tuning design

**Function:** `tune_parameters(...)`

Method:
1. Build walk-forward splits on decision times:
   - train_days/test_days/step_days
2. For each configuration:
   - evaluate under multiple cost scenarios
   - for each scenario, compute median Sharpe across folds
3. Objective:
   - robust: worst-case Sharpe across scenarios (`min_sharpe`)
   - optional: average Sharpe (`avg_sharpe`)

Outputs:
- DataFrame sorted by objective, with scenario-specific sharpes and turnover/trades stats.

---

## 3) Extension points (future upgrades)

### 3.1 Nonlinear models (GBDT)
Swap mean/risk estimators:
- replace Ridge with LightGBM / XGBoost
- keep the same feature pipeline

### 3.2 Better risk model
- quantile regression for q05/q95
- conformal intervals using rolling residual buffers

### 3.3 Microstructure-aware cost model
Replace linear cost:
- slippage increases with `logTotalP` or volatility
- maker/taker split
- impact curve based on notional

### 3.4 State-probability band enforcement
Use posterior thresholds for super hot/cold to reduce boundary mistakes.

---

## 4) Output dataset contract (per timestamp)
The backtest tape includes:
- `mu`, `var`
- `target_position`, `executed_trade`, `position`
- `fees`, `slippage_cost`, `total_cost`
- `pnl`, `equity`
- debugging: `hmm_state`, `kind`, `situation`, `route_signature`, `age_bucket`

---

# Model 1 — Execution Manual (Backtest + Tuning)

This manual explains how to run the provided reference implementation:

- `btc_model1_policy.py` (core engine)
- `run_backtest_model1.py` (single configuration backtest)
- `run_tuning_model1.py` (walk-forward tuning)

---

## 0) Files you should have

- `btc_model1_policy.py`
- `run_backtest_model1.py`
- `run_tuning_model1.py`

(And your input CSV.)

---

## 1) Environment setup

### 1.1 Python version
Recommended: Python 3.10+

### 1.2 Dependencies
Minimum:
- `pandas`
- `numpy`

Install:
```bash
pip install pandas numpy
```

---

## 2) Input data format

### 2.1 Required columns
Your CSV must have at least:

| column | type | notes |
|---|---|---|
| `time` | timestamp | bar close timestamp; UTC preferred |
| `price` | float | close price |
| `hmm_state` | int | 1..5 |
| `kind` | str | `high`, `medium`, `low` |

### 2.2 Optional columns (the model uses them automatically if present)
Liquidation:
- `TotalP_eff` (>=0)
- `NetP_eff` (signed)
- `RPN` (0..1)

HMM posterior:
- `hmm_state_conf` (0..1)  
  OR  
- `p_state_1, p_state_2, p_state_3, p_state_4, p_state_5`

### 2.3 Bar frequency
The runner can handle raw 10m bars or 30m bars.

Default decision extraction rule:
- **keep rows where `minute ∈ {0, 30}`** (30m decision bars)

If your dataset is offset (e.g., minute ∈ {5, 35}), you must change the decision rule in `FeatureConfig` inside `btc_model1_policy.py` or create your own runner.

---

## 3) Run a backtest (single configuration)

From terminal:

```bash
python run_backtest_model1.py --input your_data.csv --out bt_tape.csv --summary bt_summary.json --refit_freq 1D
```

Choose the decision policy with `--policy_mode`:
- `utility`: fully empirical table → cost-aware utility decision
- `belief`: belief target with probes/smoothing (uses empirical `mu` only as a risk cap)
- `hybrid` (recommended): belief target + empirical `mu` risk cap + cost-aware utility gating (low churn)

Risk presets:
- `--preset baseline` (default): full exposure, intended for research iteration
- `--preset low_dd10`: lower-risk preset targeting max drawdown < 10% (long-only) via macro trend filter + moderate exposure scaling (default scale ≈ `0.595`)
- `--exposure_scale <0..1>`: optional global exposure scaling; overrides preset

### Outputs
- `bt_tape.csv`: per-timestamp trade tape / equity curve
- `bt_summary.json`: summary metrics

### What to inspect in `bt_tape.csv`
Key columns:
- `time`, `price`
- `mu`, `var`, `level_used`  (signal diagnostics)
- `target_position`, `executed_trade`, `position`
- `fees`, `slippage_cost`, `total_cost`
- `pnl`, `equity`

---

## 4) Run walk-forward tuning

```bash
python run_tuning_model1.py --input your_data.csv --out tuning_results.csv --train_days 180 --test_days 30 --step_days 30 --refit_freq 1D
```

### Output
- `tuning_results.csv` ranked by `objective` descending

The default objective is **robust**:
- evaluate each parameter set under multiple cost scenarios
- score = worst-case (minimum) median Sharpe across scenarios

---

## 5) Selecting the final configuration

A practical workflow:

1) Run tuning.
2) Pick the top 3–10 configs.
3) Re-run backtest for each selected config and inspect:
   - turnover
   - trades/day
   - drawdowns
   - behavior in stress periods (high TotalP / low confidence)

To hard-enforce your trade frequency preference, use:
- larger `policy.min_trade`
- larger `policy.u_min_bps`
- larger `policy.cooldown_bars`
 - `policy.max_trades_per_day` (hard daily cap)
 - `policy.max_turnover_per_day` (optional daily turnover cap)

---

## 6) Common adjustments you will likely make

### 6.1 Decision bar alignment
If your bar close timestamps are not aligned to minute 0/30, edit:

- `FeatureConfig.decision_rule`
- `FeatureConfig.decision_minutes_list`

Options:
- `"minute"` with custom minutes
- `"every_n"` for a clean “every N bars” downsample

### 6.2 Cost model realism
The reference backtest uses a simple linear cost:
\[
cost = |Δposition| \cdot (fee\_bps + slip\_bps)
\]

You can replace this in `run_walkforward_backtest()` with:
- a volatility-dependent slippage model
- an intensity-dependent model (worse during high `TotalP_eff`)
- maker/taker split

### 6.3 Intensity overlay bins
Tune:
- `table.totalp_bins` (3 or 5)
- `table.min_eff_n_for_intensity`

More bins = more granularity but more sparsity.

### 6.4 Posterior mixing thresholds
Tune:
- `table.conf_lo`, `table.conf_hi`
- `table.conf_depth_cut`

If you see poor behavior at regime boundaries, widen the mixing region:
- lower `conf_lo`
- raise `conf_hi`

---

## 7) Troubleshooting

### “Missing required columns”
Make sure your CSV includes:
- `time`, `price`, `hmm_state`, `kind`

### “Not enough data to create splits”
Increase data length or reduce:
- `train_days`, `test_days`, `step_days`

### Too many trades / churn
Increase:
- `policy.min_trade` (0.10)
- `policy.u_min_bps` (1.0–2.0)
- `policy.cooldown_bars` (2–3)
Or add `policy.churn_eta` > 0.

---

## 8) What is *not* included (by design)
- funding PnL for perps (you can add it to `pnl` easily once you have funding series)
- leverage and margin model (positions are fractional notional)
- multi-asset portfolio logic (BTC-only)

---

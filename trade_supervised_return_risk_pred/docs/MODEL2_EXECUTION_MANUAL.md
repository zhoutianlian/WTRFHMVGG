# Model 2 — Execution Manual (Backtest + Tuning)

This manual explains how to run Model 2:

- `btc_model2_supervised.py`
- `run_backtest_model2.py`
- `run_tuning_model2.py`

Model 2 is:
**Supervised mean + risk prediction → mean-variance sizing → turnover-controlled execution**

---

## 0) Dependencies
Python 3.10+

Install:
```bash
pip install pandas numpy scikit-learn
```

---

## 1) Input CSV format

### 1.1 Required columns
| column | notes |
|---|---|
| `time` | bar close timestamp; UTC recommended |
| `price` | close price |
| `hmm_state` | integer 1..5 |
| `kind` | `high` / `medium` / `low` |

### 1.2 Optional columns (used automatically if present)
Liquidations:
- `TotalP_eff`, `NetP_eff`, `RPN`

Difference:
- `x`

HMM posterior:
- `p_state_1..p_state_5` or `hmm_state_conf`

---

## 2) Decision bar selection (30m)
Default behavior:
- keeps rows where timestamp minute is in `{0, 30}`

If your timestamps are offset (e.g., `{5,35}`), edit:
- `FeatureConfig.decision_minutes_list` inside `btc_model2_supervised.py`
or write your own runner that sets it.

---

## 3) Run a walk-forward backtest
```bash
python run_backtest_model2.py --input your_data.csv --out bt_tape_model2.csv --summary bt_summary_model2.json --refit_freq 1D
```

Outputs:
- `bt_tape_model2.csv` trade tape / equity curve
- `bt_summary_model2.json` metrics

Key columns in the tape:
- `mu`, `var`
- `target_position`, `executed_trade`, `position`
- `fees`, `slippage_cost`, `total_cost`
- `pnl`, `equity`

---

## 4) Run parameter tuning (walk-forward grid search)
```bash
python run_tuning_model2.py --input your_data.csv --out tuning_results_model2.csv --train_days 180 --test_days 30 --step_days 30 --refit_freq 1D
```

Output:
- `tuning_results_model2.csv` sorted by `objective` (robust worst-case Sharpe by default)

---

## 5) Recommended tuning workflow (production-oriented)
1) Run tuning with the provided small grid.
2) Select top 3–10 parameter sets.
3) Re-run backtests for those configs and inspect:
   - turnover
   - trades/day (target ~0–5/day)
   - max drawdown
   - behavior in high liquidation intensity regimes (`logTotalP` high)

To reduce churn:
- increase `exec.min_trade` (0.10)
- increase `exec.u_min_bps` (1.0–2.0)
- increase `exec.cooldown_bars` (2–3)
- set `exec.use_buckets=True`

---

## 6) Notes / assumptions to verify
- `kind` and `x` are assumed **event-time aligned** (past-only) as in your difference design. If your live pipeline computes them with any future dependency, shift them by 1 bar. fileciteturn0file0
- Costs are modeled as linear bps per turnover. If your execution quality varies with stress, extend the cost model to depend on `logTotalP` and volatility.

---

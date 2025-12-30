# Manual: Running the Duration-Aware Mixture-of-Experts Forecasting System

This guide explains how to use the codebase end to end, including required inputs, configuration, execution, and outputs.

## 1) Prerequisites
- Python 3.9+ recommended.
- Install dependencies: `pip install pandas numpy scikit-learn plotly joblib`.
- DataFrame must include at least: `time` (datetime), `price` (close), `hmm_state` (int 1..5).
- Optional but recommended liquidation inputs (mapped internally):
  - `fll_cwt_kf` -> `P_eff_L` (effective long pressure)
  - `fsl_cwt_kf` -> `P_eff_S` (effective short pressure)
  - `diff_ls_cwt_kf` -> `NetP`
  - `risk_priority_number` -> `RPN`
- Optional: `hmm_state_conf`.
- Logging: call `setup_logging(log_dir="liq_exp_moe/logs")` (from `log_config.py`) or set `log_dir` in `liq_exp_moe/configs/run.json`. Uses `force=True`; log file is `app.log` with date suffix.

## 2) Key Concepts
- **Bar size:** 10 minutes.
- **Horizon:** 30 minutes (`H=3` bars) target `y_fwd = log(price_{t+3}/price_t)`.
- **Rolling training window:** 365 days ending at `T - H*bar_size` to avoid lookahead.
- **Refit cadence:** Every 144 bars (~1 day) by default; predictions every bar.
- **Outputs per bar:** `mu_liq`, `mu_px`, `w_liq`, `mu_mix`, conformal interval (`lo_95`, `hi_95`), plus diagnostics (`p_exit`, `mu_stay`, `mu_exit`).

## 3) Minimal Usage
```python
import pandas as pd
from backtest import run_walk_forward, BacktestConfig

# df must have time, price, hmm_state (and optional mapped liquidation cols, hmm_state_conf)
df = pd.read_parquet("your_data.parquet")

cfg = BacktestConfig()  # defaults per design
result = run_walk_forward(df, cfg)
print(result[["time", "mu_mix", "lo_95", "hi_95"]].tail())
```

## 4) Train, Save, Load, and Forecast (production workflow)
- **Train & save from historical data (latest window `[T-365D, T-H]`):**
```python
from backtest import BacktestConfig, train_and_save
from log_config import setup_logging

setup_logging(log_dir="logs")  # daily log files under logs/
cfg = BacktestConfig(refit_every=144)  # adjust refit_every to your N-hour schedule if needed
artifacts = train_and_save(df, path="model.joblib", config=cfg)
```

- **Load and forecast on new data (no retrain):**
```python
from backtest import load_artifacts, predict_with_artifacts
from log_config import setup_logging

setup_logging(log_dir="logs")
artifacts = load_artifacts("model.joblib")
new_df = pd.read_parquet("new_data.parquet")  # must include time, price, hmm_state (+ optional fields)
preds, artifacts = predict_with_artifacts(new_df, artifacts)
print(preds[["time", "mu_mix", "lo_95", "hi_95"]].tail())
# re-save updated conformal state if desired
from backtest import save_artifacts
save_artifacts(artifacts, "model.joblib")
```

- **Retrain every N hours:** schedule `train_and_save` (e.g., via cron) on the freshest history, with `refit_every` set to `N*60/10` bars for consistency with backtests.

## 5) Configuration Knobs (`BacktestConfig`)
- `horizon`: forecast steps (default 3).
- `bar_minutes`: bar size minutes (10).
- `train_days`: rolling window length (365).
- `refit_every`: bars between refits (144).
- `min_train_samples`: minimum rows to fit models (500).
- `kappa`: shrinkage strength for hierarchical means (50).
- Feature lists: `hazard_features`, `price_features`, `gate_features`.
- Nested configs:
  - `HazardConfig`: per-state modeling, min samples, max iterations.
  - `PriceExpertConfig`: ridge `alpha`, include state one-hot.
  - `GateConfig`: folds, min train per fold, include state one-hot.
  - `ConformalConfig`: `alpha`, window_days, buffer limits, fallback_scale.
  - `AgeBucketConfig`: age bucket edges/labels.

## 6) Data Expectations and Safety
- Call `run_walk_forward` with unsorted data; `validate_and_sort` enforces ordering.
- No-lookahead: training cut at `T - H`, gate cross-fit uses only past folds, conformal residuals added when `y_fwd` is observable (`t+H`).
- Missing liquidation fields: pipeline degrades gracefully (fills NaN, hazard/gate fall back to base rates or zeros).

## 7) Outputs
Returned DataFrame includes:
- Original: `time`, `price`, `hmm_state`.
- Features: `logp`, `r_10m`, `mom_*`, `vol_*`, `episode_id`, `age_in_state`, `prev_distinct_state`, `situation`, `age_bucket`, liquidation metrics (if available), `exit_next_H` (training diagnostic).
- Predictions: `p_exit`, `mu_stay`, `mu_exit`, `mu_liq`, `mu_px`, `w_liq`, `mu_mix`.
- Uncertainty: `lo_95`, `hi_95`.
- Target for evaluation: `y_fwd` (not used in inference at time t).

## 8) Extending / Tuning
- Increase `refit_every` to reduce compute or decrease for fresher fits.
- Adjust `kappa` to control shrinkage (higher = more pooling).
- Tune `PriceExpertConfig.alpha` for bias-variance trade-off.
- Add gating/hazard features when new microstructure data arrives.
- Implement segmented evaluation with `metrics.segmented_metrics` on `hmm_state`, `situation`, or `age_bucket`.
- Persist and reload models via `train_and_save` / `predict_with_artifacts` + `save_artifacts` to avoid cold starts between sessions.

## 9) Running (from repo root)
- Execute: `python liq_exp_moe/example_run.py`
- Uses `liq_exp_moe/configs/run.json` by default (input: `liq_pressure_hmm/output/hmm_state.csv`, outputs under `liq_exp_moe/predictions/`).
- Show effective config + resolved paths: `python liq_exp_moe/example_run.py --print-config`
- Override task without editing config: `python liq_exp_moe/example_run.py --task walk_forward`

## 10) Visualization
- Module: `visualization.py` (requires Plotly).
- Expected vs realized returns:
```python
from visualization import plot_expected_vs_real_return
fig = plot_expected_vs_real_return(result_df, output_html="outputs/expected_vs_real.html")
```
- The expected vs real plot now includes the diff (`real - expected`) as a secondary axis and marks extreme differences (top/bottom ~2.5%) for quick inspection.
- Price + expected return with HMM shading:
```python
from visualization import plot_price_expected_with_states
fig = plot_price_expected_with_states(result_df, output_html="outputs/price_expected_states.html")
```
- Both plots include hover tooltips, range selector buttons, and a range slider for time selection.
- The `outputs/` directory is created automatically if missing; change the path as needed.
- HMM states are shown as background colored bands (paper-wide rectangles) behind the price/return traces.
- Legend includes per-state color swatches for quick identification.

## 11) Operational Notes
- Ensure HMM states are precomputed and stable; if soft states become available, extend models to consume probabilities.
- Monitor logs (`liq_exp_moe/logs/app.log*` by default) for warnings about missing features or insufficient training data.
- Conformal intervals need residual warm-up; fallback scale uses initial training std of `y_fwd`.

## 12) Evaluation Checklist
- Accuracy: compute MAE, RMSE, IC, and directional accuracy on out-of-sample predictions.
- Segmented diagnostics: break metrics out by `hmm_state`, `situation`, `age_bucket`, and liquidation intensity buckets (e.g., `TotalP` quantiles) using `metrics.segmented_metrics`.
- Interval calibration: check coverage of conformal intervals (e.g., 95% target) overall and per segment; inspect residual quantiles.
- Overlap caution: for hypothesis tests, prefer non-overlapping timestamps (every `H` bars) or block bootstrap for overlapping targets.
- Stability: track rolling IC/MAE; alert on sustained degradation.
- Economic sanity: inspect signed IC/directional accuracy by regime/situation to validate continuation vs exit-repair behavior.
- Helper code: use `evaluation.evaluate_predictions(df, segment_cols=["hmm_state","situation","age_bucket","intensity_decile"])` to compute overall metrics, segmented metrics, and coverage in one call.

## 13) Incremental append to predictions
- Purpose: run predictions only for new rows added to `liq_pressure_hmm/output/hmm_state.csv` (or configured input) and append them to existing outputs.
- Default behavior: `python liq_exp_moe/example_run.py` runs `append_new_predictions` using `liq_exp_moe/configs/run.json`.
- Under the hood: loads `liq_exp_moe/predictions/moe_exp.csv`, finds rows in input with `time` greater than the last predicted timestamp, runs `run_walk_forward_time_window` on that slice, appends, and rewrites both `liq_exp_moe/predictions/moe_exp.csv` and `liq_exp_moe/predictions/moe_exp_subset.csv`.
- If no newer timestamps exist, it exits without changes.

## 14) File Map
- `data.py`: Validation and sorting.
- `features.py`: All feature engineering and labels.
- `models/hazard.py`: Exit hazard logistic models.
- `models/liq_expert.py`: Duration stats + liquidation expert mean.
- `models/price_expert.py`: Ridge price-action expert.
- `models/gate.py`: Cross-fit labels + logistic gate.
- `uncertainty.py`: Conformal residual buffer.
- `backtest.py`: Walk-forward orchestration.
- `train_and_save`, `predict_with_artifacts`, `save_artifacts`, `load_artifacts`: model persistence and reuse helpers (in `backtest.py`).
- `visualization.py`: Interactive Plotly charts for expected vs realized returns, and price/expected with HMM shading.
- `log_config.py`: Daily rotating logging setup (logs stored under `logs/`).
- `metrics.py`: Evaluation utilities.
- `example_run.py`: Config-driven runner/CLI (`--config`, `--task`).

# Duration-Aware Mixture-of-Experts (HMM + Situation + HSMM-Style Duration + Gate)

This document records the implemented model structure, the function of each module, and key functions in the codebase.

## Overview
- **Objective:** Predict 30-minute forward log return on 10-minute BTC bars using a duration-aware mixture-of-experts architecture.
- **Experts:** (A) Liquidation/situation/duration expert with HSMM-style exit hazard and hierarchical shrinkage. (B) Price-action ridge regression.
- **Gate:** Logistic gate trained via time-ordered cross-fitting to decide which expert dominates.
- **Uncertainty:** Rolling conformal predictive intervals on mixture residuals.
- **Regime:** Uses precomputed 5-state HMM regimes; supports optional liquidation features.

## Data & Features Pipeline (`data.py`, `features.py`)
- `validate_and_sort(df)`: Ensures required columns (`time`, `price`, `hmm_state`) and sorts by time.
- `make_features(df, horizon, age_cfg)`: End-to-end feature builder.
  - Base: `logp`, `r_10m`, `y_fwd`.
  - Liquidation (mapped from external columns): `fll_cwt_kf`→`P_eff_L`, `fsl_cwt_kf`→`P_eff_S`, `diff_ls_cwt_kf`→`NetP`, `risk_priority_number`→`RPN`; derived: `TotalP`, `dom`, `logTotalP` (degrades gracefully if missing).
  - Episode/duration: `episode_id`, `age_in_state`, `prev_distinct_state`, `situation`, `age_bucket`.
  - Price action: `mom_1h/3h/12h`, `vol_1h/3h/12h`.
  - Exit label: `exit_next_H` indicating state change within horizon (training only).
- `AgeBucketConfig`: Configurable deterministic age buckets.

## Models
### Hazard Model (`models/hazard.py`)
- Purpose: Estimate exit probability within horizon.
- `HazardModel(feature_cols, config)`: Logistic regression with optional per-state specialization.
- `fit(df)`: Trains pooled and per-state models on `exit_next_H`.
- `predict_proba(df)`: Predicts `p_exit`; falls back to base rate if features unavailable.

### Duration Stats & Liquidation Expert (`models/liq_expert.py`)
- Purpose: Capture continuation vs exit dynamics conditioned on situation, age, and state.
- `DurationStats.fit(df)`: Computes hierarchical means for `(situation, age_bucket, exit)` with shrinkage chain: situation→state_age→state→exit→global.
- `DurationStats.mean_for(...)`: Returns shrunk mean for a given key.
- `LiquidationExpert.fit(...)`: Trains hazard + duration stats.
- `predict_components(df)`: Outputs `p_exit`, `mu_stay`, `mu_exit`, `mu_liq`.

### Price Expert (`models/price_expert.py`)
- Purpose: Baseline price-action regression.
- `PriceExpert(feature_cols, config)`: Ridge regression pipeline with scaling; optional state one-hot.
- `fit(df)`: Fits on `y_fwd`.
- `predict(df)`: Predicts `mu_px`.

### Gate (`models/gate.py`)
- Purpose: Learn expert dominance.
- `crossfit_gate_labels(...)`: Time-ordered folds with a pre-fold purge/embargo (>= horizon) produce OOF `mu_liq`/`mu_px` and competition label `gate_label`.
- `GateModel.fit(df)`: Logistic regression gate on gating features (optional state one-hot).
- `predict_proba(df)`: Returns `w_liq` (weight on liquidation expert).

### Uncertainty (`uncertainty.py`)
- `ConformalInterval`: Rolling residual buffer (default 365D, capped length). Provides quantile radius and predictive interval.

## Orchestration (`backtest.py`)
- `BacktestConfig`: All hyper-parameters (horizon, refit cadence, feature lists, kappa, configs).
- `run_walk_forward(raw_df, config)`: Walk-forward loop:
  1. Build features (no lookahead).
  2. Every `refit_every` bars: slice `[T-365D, T-H]`, fit price expert, hazard + duration stats, cross-fit gate, set conformal fallback.
  3. Between refits: compute `mu_liq`, `mu_px`, `w_liq`, `mu_mix`, conformal interval; enqueue residuals for future updates.
- Output: DataFrame with original fields + features + predictions + uncertainty.

## Metrics (`metrics.py`)
- `mae`, `rmse`, `information_coefficient`, `directional_accuracy`.
- `segmented_metrics`: Per-segment breakdown (e.g., by state or situation).
- `evaluation.py`: `evaluate_predictions` aggregates overall metrics, segmented metrics (state/situation/age/intensity), and conformal interval coverage.

## Example (`example_run.py`)
- Config-driven runner/CLI (see `liq_exp_moe/configs/run.json`) for walk-forward and incremental append.
- Incremental helper `append_new_predictions`: reads latest input (`liq_pressure_hmm/output/hmm_state.csv` by default), loads historical predictions (`liq_exp_moe/predictions/moe_exp.csv`), runs `run_walk_forward_time_window` only for rows newer than the last predicted timestamp, appends results, and rewrites the full + subset CSVs.

## Persistence & Online Ops
- **Artifacts bundle (`ModelArtifacts` in `backtest.py`):** stores `price_model`, `liq_model`, `gate_model`, `conformal` state, pending residuals queue, config, and `last_refit_time`.
- **Training for deployment:** `train_and_save(raw_df, path, config)` fits on the latest window `[T-365D, T-H]`, seeds conformal from available residuals, and saves a bundle via `joblib`.
- **Inference with saved model:** `predict_with_artifacts(raw_df, artifacts)` loads models, produces `mu_liq`, `mu_px`, `w_liq`, `mu_mix`, and intervals; updates conformal if `y_fwd` is present.
- **Retrain cadence:** run `train_and_save` on fresh history every `N` hours; set `refit_every` in `BacktestConfig` to `N*60/10` bars to mirror your operational schedule when running full walk-forward backtests.

## Visualization (`visualization.py`)
- Interactive HTML plots using Plotly with range selector and range slider:
  - `plot_expected_vs_real_return`: overlays `mu_mix` vs realized `y_fwd`.
    - Includes diff series (`real - expected`) on a secondary axis and marks extreme differences (tails) for inspection.
  - `plot_price_expected_with_states`: plots price and `mu_mix` with HMM state background shading (state-specific colors) and per-state legend swatches.
- Hover shows time/value; background shading highlights regime segments; outputs can be saved to HTML for sharing.
- Default output directory for HTML exports: `outputs/` (auto-created when you pass a path).
 - State shading uses paper-wide colored rectangles for each contiguous HMM segment.

## Evaluation & Monitoring (Design)
- **Forecast accuracy:** MAE, RMSE, IC, directional accuracy on out-of-sample predictions.
- **Segmentation (required):** Evaluate metrics by `hmm_state`, `situation`, `age_bucket`, and liquidation intensity buckets (e.g., `TotalP` quantiles) to confirm regime-awareness.
- **Tail/interval calibration:** Check empirical coverage of conformal intervals (e.g., 95% target) overall and per regime; plot residual quantiles.
- **Overlap handling:** For statistical tests, prefer non-overlapping timestamps (every H bars) or use block bootstrap for IC/sign tests due to overlapping targets.
- **Horizon-aligned leakage check:** Ensure evaluation window excludes the last H bars if targets unavailable; log warnings for any NaN targets.
- **Stability monitoring:** Track rolling IC/MAE over time; alert on degradation beyond thresholds.
- **Economic sanity:** Directional accuracy and signed IC per state/situation to verify liquidation-continuation vs exit-repair hypotheses.

## Logging (`log_config.py`)
- `setup_logging(log_dir="logs")`: configures root logger with daily-rotating file handler under `logs/` (auto-created) and console output; filenames carry the current date. Uses `force=True` to override prior handlers.
- All scripts should call `setup_logging()` once at startup to centralize per-day logs (see `logs/app.log`).

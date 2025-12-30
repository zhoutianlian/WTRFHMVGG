# FHMV Refine — Market Status (Production-Oriented)

This package implements a **strictly causal** pipeline that turns your liquidation / HMM / MOE / difference stack
into a **financially interpretable market status** that is:

- continuous (smooth score)
- tradeable (explicit timing)
- robust (no future data)
- interpretable (dominant final regime in `{ST, VT, RC, RHA, HPEM, AMB}`)
- optionally stable (`market_status` constrained to last **≥ 12 hours**)
- designed for monthly retraining (every **30 days**)

## 1) Trading convention (no ambiguity)

Assume decision cadence = `decision_minutes` (default **10 minutes**).

At each decision timestamp `t` (bar close):

1. Compute all features using data **≤ t**.
2. Run FHMV **filtered** inference (no smoothing / no forward-backward).
3. Map latent regimes → forward return distribution using **training-only** estimates.
4. Compute continuous `score(t)` and long-only `pos(t) ∈ [0,1]`.
5. **Execute at bar close** `P_t` (or next bar open if you prefer; adjust in backtest).

Hold the position for the next horizon (default **30 minutes**), i.e. `[t, t+30m]`.

## 2) Feature engineering (selected features)

The feature builder computes:

### Inputs (raw_df / period_records.csv)

`fhmv_refine.features.build_feature_matrix()` expects a DataFrame (or CSV) with:



Required:
- `time`: timestamp (ISO string ok). Parsed as UTC, sorted, de-duplicated.
- `price`: bar close price (float).

Optional (enable more feature blocks):
- Liquidation (canonical): `TotalP_eff` (>=0), `NetP_eff` (signed), `sdom` (signed), `RPN` (risk priority number).
- Liquidation (auto-mapped aliases):
  - `total_ls_cwt_kf` → `TotalP_eff`
  - `diff_ls_cwt_kf` → `NetP_eff`
  - `diff_dom_ls_cwt_kf` → `sdom` (and `dom = |sdom|` is derived)
  - `risk_priority_number` → `RPN`
- Liquidation side magnitudes (optional): `fll_cwt_kf`, `fsl_cwt_kf` (enables spike/ROC features)
- HMM: `p_state_*` columns (e.g. `p_state_1..5`) **or** `hmm_state` (int); optional `hmm_state_conf`.
- MOE forecast: `mu_mix` (forecast made at time `t` for the next `horizon_minutes` return).
- Difference: if you do not have `mu_mix`, you can provide `x` (float) and `kind` (`high|medium|low`).

Notes:
- If `FeatureConfig.bar_minutes` is `None`, bar size is inferred from the median timestamp delta (needs ≥3 rows).
- `decision_minutes` must be a multiple of `bar_minutes` if you use resampling.

### Using `features.py` directly

Minimal usage (base-bar features):
```python
import pandas as pd
from fhmv_refine.config import FeatureConfig
from fhmv_refine.features import build_feature_matrix

raw_df = pd.read_csv("fhmv_refine/input/period_records.csv")
df_base, bar_minutes = build_feature_matrix(raw_df, FeatureConfig())
```

To match training/inference (resample to decision cadence and recompute stable features):
```python
import pandas as pd
from fhmv_refine.config import FeatureConfig
from fhmv_refine.features import (
    build_feature_matrix,
    resample_to_decision_bars,
    compute_price_features,
    compute_liquidation_features,
    compute_state_features,
    compute_difference_features,
)

raw_df = pd.read_csv("fhmv_refine/input/period_records.csv")
fcfg = FeatureConfig(decision_minutes=10, horizon_minutes=30)
df_base, bar_minutes = build_feature_matrix(raw_df, fcfg)
df_dec = resample_to_decision_bars(df_base, bar_minutes=bar_minutes, decision_minutes=fcfg.decision_minutes)
df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=fcfg.decision_minutes, cfg=fcfg)
df_dec = compute_liquidation_features(df_dec, bar_minutes=fcfg.decision_minutes, cfg=fcfg)
df_dec = compute_state_features(df_dec, bar_minutes=fcfg.decision_minutes, cfg=fcfg)
df_dec = compute_difference_features(df_dec, bar_minutes=fcfg.decision_minutes, cfg=fcfg)
df_dec = df_dec.set_index("time")
```

### Liquidation stress + direction
- `logTotalP = log(1 + TotalP_eff)`
- `sdom` (preferred): provided directly (e.g. `diff_dom_ls_cwt_kf`), otherwise `NetP_eff / (TotalP_eff + eps)`
- `dom` (preferred): `|sdom|`, otherwise `|NetP_eff| / (TotalP_eff + eps)`
- `RPN`: risk priority number (e.g. `risk_priority_number`)
- rolling robust z-scores (past-only): `z_logTotalP`, `z_dom`, `z_sdom`, `z_RPN`
- Spike (KAMA, if `fll_cwt_kf`/`fsl_cwt_kf` exist): `fll_spike_kama`, `fsl_spike_kama`
- ROC dynamics (EWM-smoothed, if `fll_cwt_kf`/`fsl_cwt_kf` exist): `fll_roc1`, `fll_roc2`, `fsl_roc1`, `fsl_roc2`




### HMM soft regime
- `p_state_1..p_state_5` if present; otherwise one-hot from `hmm_state`
- confidence: `hmm_conf` and `hmm_entropy`
- `age_in_state` and `age_bucket` (causal given the state sequence)

### Difference signal
Note: this block replaces the previous explicit Absorption feature; it acts as the proxy signal for “ineffective pressure” / extremes.
- If `mu_mix` exists, the package **recomputes** strictly-causal difference features at *event time*:
  - `diff_err`, `diff_z`, `x` (Student-t robust Kalman, filtering only)
  - `kind` and `kind_enc`
- If `mu_mix` is missing, it uses provided `x` / `kind` as-is.

### Price action
- log returns, momentum and realized volatility on rolling windows:
  - `r_bar`
  - `mom_60m, mom_180m, mom_720m`
  - `vol_60m, vol_180m, vol_720m`
- `T` = trend proxy used by FHMV leverage transition
- `kalman_slope` = Kalman-filtered price slope, normalized by price (approx return/bar)
- `vol_adaptive` = adaptive volatility from short/long rolling vol of `r_bar`

## 3) Model structure

### 3.1 FHMV (latent microstructure regimes)
We train the FHMV model (Student-t mixture emissions, factorial latent state) on the engineered features.

### 3.2 Collapse combined states → final regimes
FHMV combined states can be numerous (Cartesian product).  
When `num_final_regimes = 6` (default), we map combined states into the 6 FHMVResearch regimes:
`ST, VT, RC, RHA, HPEM, AMB`.

The mapping is training-only and uses probability-weighted state profiles over key signals
(trend strength, volatility, liquidation stress, difference “extremeness” proxy, RPN bias).

If `num_final_regimes != 6`, the pipeline falls back to generic clustering-based collapse for interpretability.

### 3.3 Financial meaning layer (regime → distribution)
On each monthly refit, we estimate per-final-regime:

- expected forward return `mu_r`
- tail risk proxy `CVaR_5%` (left tail)

Then for each time `t`, with regime probabilities `p_r(t)`:

- `Eret(t) = Σ p_r(t) * mu_r`
- `Risk(t) = Σ p_r(t) * |CVaR_r|`

Score:
`score_raw = score_scale * Eret / (Risk + eps)`  
where `score_scale` defaults to `MarketStatusConfig.score_scale = 100` (numeric convenience; tune together with thresholds).

### 3.4 Market status stability (≥ 12 hours)
We produce:

- continuous `score(t)` smoothed by EMA with **12h half-life**
- discrete `status(t) ∈ {ST, VT, RC, RHA, HPEM, AMB}` as the **dominant** final regime (argmax of `p_*`)
- optional discrete `market_status(t) ∈ {BULL, NEUTRAL, BEAR}` derived from the score via:
  - hysteresis thresholds
  - **minimum duration constraint** = 12h (hard)

The 6-state `status` is meant for regime analysis and visualization.
The 3-state `market_status` is optional and is useful if you want a slower-moving human/trading label.

Risk management uses a separate `risk_override` flag (tail-risk above a training quantile) to force `pos=0` **without changing** the discrete status, preserving the ≥12h duration guarantee.
If regime `AMB` is present in the final regime set, `amb_override` can also force `pos=0` when `p_AMB` is high (see `MarketStatusConfig.amb_prob_risk_off`).

Trading uses the continuous score + confidence-scaled position.

## 4) Monthly retraining (“keep learning”)
Training is executed at an as-of time `T` using only data strictly before `T`:

- training window: last `train_lookback_days` ending at `T - embargo` (set `train_lookback_days=0` for all history)
- robust scaling fit on training window only
- warm start: previous month parameters are used as initialization if features match,
  and only `warm_start_em_iters` EM iterations are run.

## 5) Backtest plan (walk-forward, robust)
Backtest uses monthly retrain and filtered inference:

- retrain every 30 days (config)
- predict for next segment until next retrain
- trade every decision bar close
- long-only position in [0,1]
- transaction costs modeled on turnover

**Key robustness choices**
- evaluation uses non-overlapping decision cadence
- no global scaling
- no smoothing inference
- no use of future data for mapping or thresholds

## 6) How to run

Notes:
- Replace `./fhmv_refine/input/period_records.csv` with your own dataset path (repo sample: `./fhmv_refine/input/period_records.csv`).
- The example config is `./fhmv_refine/configs/feature_engineering.example.json`.
- For training speed, set `fhmv.engine` to `"fast"` in the config (see below).

### Run feature engineering (export features)
```bash
python -m fhmv_refine.cli_features --csv ./fhmv_refine/input/period_records.csv --out ./fhmv_refine/feature/features.parquet --config ./fhmv_refine/configs/feature_engineering.example.json
```

Notes:
- `--level decision` (default) outputs the same decision-cadence feature frame used by training/inference (resample + recompute).
- Config `feature` maps directly to `FeatureConfig` fields in `fhmv_refine/config.py`.
- Set `output.level` / `output.format` / `output.only_model_features` in the JSON config, or override via CLI args.

Engine selection (slow vs fast):
- `fhmv.engine = "slow"` uses `fhmv_refine/vendor/fhmv_core_engine.py` (full covariance, slow).
- `fhmv.engine = "fast"` uses `fhmv_refine/vendor/fhmv_core_engine_fast.py` (diag covariance + vectorized math, much faster).
- Fast knobs (optional): `fhmv.covariance_type` (default `"diag"`), `fhmv.magnitude_update_every` (e.g. `3`), `fhmv.emission_block_size`.
  - Modeling note: `"diag"` is an approximation (drops cross-feature covariance). It often improves speed/stability, but can change learned regimes and sometimes impacts OOS performance; validate vs `"slow"` (or `"fast"` + `covariance_type="full"`).

### Train a single model (as of a timestamp)
```bash
python -m fhmv_refine.cli_train --csv ./fhmv_refine/input/period_records.csv --asof 2025-01-01T00:00:00Z --out ./fhmv_refine/models/fhmv_status_20250101.pkl --config ./fhmv_refine/configs/feature_engineering.example.json --train_lookback_days 0 --out_features ./fhmv_refine/feature/train_features.parquet --log_path ./fhmv_refine/log/train.log
```
Notes:
- `--train_lookback_days 0` uses all history strictly before `--asof` (still embargoes the last horizon to avoid label leakage).
- Omit `--train_lookback_days` to use `TrainingConfig.train_lookback_days` (default: 365 days rolling window).
Logs:
- Writes a detailed procedure log to `fhmv_refine/log/train.log` (and streams the same log to stdout).

### Inference (predict after an as-of timestamp)
```bash
python -m fhmv_refine.cli_infer --csv ./fhmv_refine/input/period_records.csv --model ./fhmv_refine/models/fhmv_status_20250101.pkl --start 2025-01-01T00:00:00Z --out_dir ./fhmv_refine/prediction
```

### Visualize (interactive HTML)
```bash
python -m fhmv_refine.cli_visualize --pred ./fhmv_refine/prediction/predictions.parquet --out_dir ./fhmv_refine/output --freq_min 10
```
Notes:
- Default shading uses `status` (the 6-state dominant regime).
- To shade by the 3-state label instead: add `--status_col market_status`.
- For a cleaner view over long periods, the default `cli_visualize` layout uses a compact regime band (`--shade_mode subplot`).

### Analyze predictions (summary + report)
```bash
python -m fhmv_refine.cli_analyze --pred ./fhmv_refine/prediction/predictions.parquet --out_dir ./fhmv_refine/analysis --horizon_min 30 --freq_min 10
```
Notes:
- Default analysis uses `status` (the 6-state dominant regime).
- To analyze the 3-state label instead: add `--status_col market_status`.

### Walk-forward backtest (monthly retrain)
```bash
python -m fhmv_refine.cli_backtest --csv ./fhmv_refine/input/period_records.csv --start 2023-01-01T00:00:00Z --end 2024-12-31T00:00:00Z --config ./fhmv_refine/configs/feature_engineering.example.json --out_features ./fhmv_refine/feature/backtest_features.parquet --out_signals ./fhmv_refine/output/signals.parquet --out_trades ./fhmv_refine/output/trades.parquet
```

Outputs:
- `fhmv_refine/output/signals.parquet`: regime probabilities, dominant regime, score, pos, status
- `fhmv_refine/output/trades.parquet`: pnl decomposition (pos, dpos, costs)
- Feature frames are computed in-memory; pass `--out_features` to `cli_train` / `cli_backtest` to persist them.
- `fhmv_refine/prediction/predictions.parquet`: inferred regime probs + dominant regime + score/pos/status (+ optional `market_status`) (from `cli_infer`)
- `fhmv_refine/output/status.html`: price chart with background status shading (from `cli_visualize`)
- `fhmv_refine/analysis/summary.json`, `fhmv_refine/analysis/performance.parquet`, `fhmv_refine/analysis/report.html`: prediction analysis outputs (from `cli_analyze`)

## 7) Production notes
For true streaming production:
- keep last filtered state (log-alpha) and update per bar
- handle missing data by forward-filling short gaps and gating risk-off on data quality
- monitor feature drift and regime entropy/confidence

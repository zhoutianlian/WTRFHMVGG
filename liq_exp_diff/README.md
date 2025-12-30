# BTC forecast-error (difference) extreme period detection (state-conditional, causal)

This project detects **periods** (contiguous intervals) where the difference between
**realized 30-minute return** and **expected 30-minute return (mu_mix)** is extremely
positive or negative.

Key features:
- **Causal per-row signal** (error is timestamped at event time; Kalman is one-sided; rolling thresholds are past-only; `kind` is computed online via hysteresis).
- **Heavy-tail robust Kalman** (Student-t measurement model; no clipping needed).
- **State-conditional** thresholds using `hmm_state` (aligned to forecast-time or event-time).
- Offline period summaries via **hysteresis** + **min duration** + **gap merging** (do not use as a bar-by-bar trading signal without an explicit delay).

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
python run_pipeline.py --input /path/to/moe_exp_subset.csv --output_dir out
```

Optionally pass a config:
```bash
python run_pipeline.py --input moe_exp_subset.csv --output_dir out --config config.json
```

## Visualize
```bash
# after running the pipeline (needs period_records_full.csv.gz)
python -m btc_diff.visualization --records output/period_records_full.csv.gz --out output/diff_price_view.html
```
The HTML has dual axes (difference left, price right), subtle hmm_state background bands, high/low fills, and quick time selectors (1d/3d/7d/30d/90d/all) plus a draggable range slider.

## Outputs
- `config.json` - config snapshot
- `features.csv.gz` - enriched per-row features (err, z, x, weights, etc.)
- `period_records_full.csv.gz` - 10-minute records with causal `kind` label (`high` / `low` / `medium`) plus key fields
- `period_records_light.csv` - slim view with `time, price, hmm_state, x, kind`
- `thresholds_by_state.csv` - summary of thresholds used on the **training window** (train_test mode) or last rolling window
- `threshold_schedule.csv.gz` - rolling mode: per-recalibration thresholds (audit trail)
- `extreme_periods_state_conditional.csv` - detected intervals with metrics (offline post-processed)
- `extreme_periods_high.csv`, `extreme_periods_low.csv` - split views

## Notes on causality
- Error is defined at **event time** t (known at t):
  - `ret_real[t] = price[t] / price[t-h] - 1`
  - `mu_used[t] = mu_mix[t-h]`
  - `err[t] = ret_real[t] - mu_used[t]`
- Rolling MAD uses trailing windows only (includes current err, which is known at t).
- Kalman is a one-sided filter (not a smoother).
- Rolling thresholds at index i are computed from `[i-lookback, i)` (exclude i).

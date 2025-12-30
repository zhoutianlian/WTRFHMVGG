# Code Design

## Modules
- `features.py`
  - loads and validates data
  - computes causal feature set (liq + HMM + difference + price action)
  - resamples base bars → decision bars (optional)

- `scaling.py`
  - robust z-score scaler (median/MAD) fit on training window only

- `trainer.py`
  - trains FHMV via warm-start-capable EM loop
  - collapses combined states into final regimes (FHMV6 mapping when `num_final_regimes=6`)
  - builds `RegimeReturnMap` (mu/vol/CVaR per regime)
  - writes a single `ModelArtifact` pickle used for production inference
  - selects FHMV engine (`slow` vs `fast`) via `cfg.fhmv.engine`

- `inference.py`
  - loads an artifact
  - computes filtered regime probabilities
  - produces `score`, `pos`, and discrete `status` using hysteresis and min-duration

- `visualize.py`
  - generates interactive Plotly HTML charts (price + background status shading)

- `analysis_predictions.py`
  - summarizes prediction outputs (status counts/durations, regime entropy/maxp)
  - computes forward-return/PnL diagnostics from `price` and `pos`

- `backtest.py`
  - walk-forward monthly retrain backtest
  - long-only PnL with turnover costs

- `cli_train.py`, `cli_backtest.py`, `cli_features.py`, `cli_infer.py`, `cli_visualize.py`, `cli_analyze.py`
  - simple command-line entrypoints

## Production adaptation
For true streaming:
- keep last filtered state and update per bar
- monitor:
  - feature drift (z-scores)
  - regime entropy/confidence
  - realized vs expected errors
  - missing data rate

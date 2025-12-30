# liq_dataflow design

## Overview

`liq_dataflow` is a self-contained pipeline that:
1) downloads liquidation + price data,
2) preprocesses and detrends signals,
3) computes features and trading signals,
4) writes artifacts under `liq_dataflow/data/`,
5) optionally sends updates via a Tencent WeCom bot.

The primary entrypoint is `python -m liq_dataflow.scripts.run_trf_new_hourly`.

## Dataflow (high level)

`detrend_model.pipline.TrendRiskFactorStrategy.run()` orchestrates:
- `download_data()` → writes `data/raw/*`
- `preprocess_data()` → writes `data/clean/*`
- `feature_engineering()` → writes `data/features/features_*.csv`
- `feature_visualization()` → writes:
  - `data/features/rpn_features-latest.html`
  - `data/features/rpn_dominance-latest.html`
  - `data/features/rpn_features-3M-<YYYY-MM-DD-HH>.png`
  - `data/features/rpn_dominance-3M-<YYYY-MM-DD-HH>.png`
- `signal_generation()` → writes `data/signal/*`
- `signal_release()` → writes `data/release/*` (reports + signal dashboards)

## Module responsibilities

### `liq_dataflow/core_config`
- Global runtime config and paths (`ROOT_DIR`, `DATA_DIR`, `LOGS_DIR`, `IS_TESTING`).

### `liq_dataflow/core`
- Strategy framework and cross-cutting infrastructure.
- Key pieces:
  - `core.base_pipeline.BaseStrategy`: pipeline skeleton + directory preparation.
  - `core.logger.Logger`: file-based logging.
  - `core.signal_tracker.SignalTracker`: signal history persistence.
  - `core.param_manager.ParameterManager`: runtime-tunable params.

### `liq_dataflow/detrend_model`
- The (single) model implementation.
- Key pieces:
  - `pipline.TrendRiskFactorStrategy`: the end-to-end pipeline for TRF.
  - `feature_engineering_*`: feature construction and binning logic.
  - `signal_generation.py`: converts features into signal columns.
  - `signal_release.py`: writes user-facing plots/reports.

### `liq_dataflow/download`
- External data access (Glassnode).
- `download_glassnode.GlassnodeClient` handles API calls and config loading.

### `liq_dataflow/visualizer`
- Plot outputs.
- `visualizer.py`: Matplotlib PNG generation helpers.
- `plotly_trf.py` / `plotly_signal.py`: HTML dashboards (Plotly, CDN JS).

### `liq_dataflow/robot_tencent`
- Optional external notification transport (WeCom bot).
- Guarded by `core_config.settings.IS_TESTING`.

### `liq_dataflow/scheduler`
- Optional APScheduler-based wrapper around tasks.
- `scheduler.tasks.task_trf` calls the strategy on an interval.

### `liq_dataflow/utils`
- Small shared utilities: config loading (`config_loader.py`), time helpers (`time.py`).

### `liq_dataflow/scripts`
- CLI entrypoints intended to be run from repo root with `python -m ...`.
- `run_trf_new_hourly.py` schedules or runs the strategy once.


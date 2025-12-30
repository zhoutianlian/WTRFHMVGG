# liq_pressure_hmm design

## Overview

`liq_pressure_hmm` is a small, self-contained pipeline that:
1) builds a merged 10-minute dataset (`price + liquidation features`),
2) trains a Gaussian HMM on strictly causal (past-only) features,
3) applies the model using **filtered** (online-safe) inference and a debounced state decoder,
4) writes an interactive Plotly HTML dashboard for inspection.

The main entrypoint is `python -m liq_pressure_hmm.feature_plie_HMM`.

## Dataflow (high level)

1) **Prepare input** (`liq_pressure_hmm/feature/build_input.py`)
   - Read:
     - `liq_dataflow/data/features/features_rpn.csv`
     - `liq_dataflow/data/raw/BTC_price_10m.csv`
   - As-of merge liquidation features onto 10-minute timestamps (backward fill).
   - Write: `liq_pressure_hmm/input/BTC_price_lld_10m.csv`

2) **Feature build** (`liq_pressure_hmm/feature_plie_HMM.py`)
   - Builds past-only rolling quantile ranks over a time window (`FeatureConfig.lookback`).
   - Gaussianizes ranks (`norm.ppf`) to produce stable continuous inputs.
   - Default HMM feature set: `zRPN`, `zImb`, `zT`, optional `is_zero`.

3) **Train + relabel** (`liq_pressure_hmm/feature_plie_HMM.py`)
   - Trains `hmmlearn.GaussianHMM` with sticky initialization + multiple restarts.
   - Relabels states (training-only) so state meaning is stable across retrains.
   - Write: `liq_pressure_hmm/model/liq_hmm_bundle.joblib`

4) **Apply + export** (`liq_pressure_hmm/feature_plie_HMM.py`)
   - Applies the bundle with `InferenceConfig(mode="filtered")` by default (no future data).
   - Optionally emits `p_state_*` columns for downstream models.
   - Write: `liq_pressure_hmm/output/hmm_state.csv`

5) **Visualize** (`liq_pressure_hmm/vis_HMM.py`)
   - Writes Plotly HTML with time range controls, hover, zoom/pan, and a legend.
   - Write: `liq_pressure_hmm/output/hmm_price_states.html`

## Module responsibilities

### `liq_pressure_hmm/feature/build_input.py`
- Builds the merged 10-minute input dataset from `liq_dataflow` outputs.

### `liq_pressure_hmm/feature_plie_HMM.py`
- HMM feature engineering, training, state relabeling, and inference utilities.
- CLI runner reading `liq_pressure_hmm/configs/feature_plie_HMM.json`.

### `liq_pressure_hmm/vis_HMM.py`
- Interactive Plotly dashboards (HTML).

### `liq_pressure_hmm/configs/feature_plie_HMM.json`
- Paths and hyperparameters for end-to-end runs.


# liq_pressure_hmm manual

## 0) Run from repo root

All commands below assume your working directory is the repo root.

## 1) Build merged input (price + liquidation features)

This step reads:
- `liq_dataflow/data/features/features_rpn.csv`
- `liq_dataflow/data/raw/BTC_price_10m.csv`

and writes:
- `liq_pressure_hmm/input/BTC_price_lld_10m.csv`

Run:

```bash
python -m liq_pressure_hmm.feature.build_input
```

## 2) Train + apply + visualize (end-to-end)

Default config:
- `liq_pressure_hmm/configs/feature_plie_HMM.json`

Run:

```bash
python -m liq_pressure_hmm.feature_plie_HMM --config liq_pressure_hmm/configs/feature_plie_HMM.json
```

Outputs:
- Model bundle: `liq_pressure_hmm/model/liq_hmm_bundle.joblib`
- States CSV: `liq_pressure_hmm/output/hmm_state.csv`
- HTML dashboard: `liq_pressure_hmm/output/hmm_price_states.html`

## 3) Useful flags

Skip building the merged input (use existing `liq_pressure_hmm/input/BTC_price_lld_10m.csv`):

```bash
python -m liq_pressure_hmm.feature_plie_HMM --skip-prepare-input
```

Skip training (load existing bundle):

```bash
python -m liq_pressure_hmm.feature_plie_HMM --skip-train
```

Skip apply (load existing `hmm_state.csv`):

```bash
python -m liq_pressure_hmm.feature_plie_HMM --skip-apply
```

## 4) View the HTML dashboard

Option A: open the file directly:
- `liq_pressure_hmm/output/hmm_price_states.html`

Option B: serve the folder and view in browser/mobile:

```bash
cd liq_pressure_hmm/output
python -m http.server 8000
```

Then open:
- `http://<your-ip>:8000/hmm_price_states.html`

## 5) Notes on causality

- Feature engineering uses **past-only** rolling windows.
- Default inference uses **filtered** posteriors (`P(s_t | x_1:t)`), suitable for trading systems.
- Full-sequence decoding (`viterbi` / `smoothed`) is intentionally guarded by `InferenceConfig.allow_future`.


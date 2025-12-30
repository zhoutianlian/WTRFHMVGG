# liq_dataflow manual

## 0) Run from repo root

All commands below assume your working directory is the repo root.

## 1) Run update once

```bash
python -m liq_dataflow.scripts.run_trf_new_hourly --once
```

Outputs go under:
- `liq_dataflow/data/raw`
- `liq_dataflow/data/clean`
- `liq_dataflow/data/features`
- `liq_dataflow/data/signal`
- `liq_dataflow/data/release`

## 2) Run TRF update every hour

Run once and exit:

```bash
python -m liq_dataflow.scripts.run_trf_new_hourly --once
```

Run every hour at the top of the hour (and run once immediately on start):

```bash
python -m liq_dataflow.scripts.run_trf_new_hourly --run-on-start --minute 0
```

If you want UTC explicitly:

```bash
python -m liq_dataflow.scripts.run_trf_new_hourly --run-on-start --minute 0 --timezone UTC
```

Optional: write outputs somewhere else:

```bash
python -m liq_dataflow.scripts.run_trf_new_hourly --once --data-dir /path/to/output
```

## 3) Visualizations

TRF feature dashboards are written as Plotly HTML:
- `liq_dataflow/data/features/rpn_dominance-latest.html` (all data)
- `liq_dataflow/data/features/rpn_features-latest.html` (all data, hourly)

Static feature snapshots (3M) are written as PNG:
- `liq_dataflow/data/features/rpn_dominance-3M-<YYYY-MM-DD-HH>.png`
- `liq_dataflow/data/features/rpn_features-3M-<YYYY-MM-DD-HH>.png`

To view from phone/browser, serve the folder:

```bash
cd liq_dataflow/data/features
python -m http.server 8000
```

Then open:
- `http://<your-ip>:8000/rpn_features-latest.html`
- `http://<your-ip>:8000/rpn_dominance-latest.html`

The plots include time range controls and mouse/touch interactions (drag to zoom, pan, hover).

To update just the feature dashboards from existing data (no download/feature recompute):

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
from liq_dataflow.visualizer.plotly_trf import write_trf_dominance_dashboard, write_trf_features_dashboard

features_dir = Path("liq_dataflow/data/features")
df = pd.read_csv(features_dir / "features_rpn_bin.csv")
write_trf_dominance_dashboard(df, features_dir / "rpn_dominance-latest.html", duration=None, freq="1H", max_points=None)
write_trf_features_dashboard(df, features_dir / "rpn_features-latest.html", duration=None, freq="1H", max_points=None)
PY
```

## 4) Config notes

- Glassnode API key: edit `liq_dataflow/download/config.yaml`.
- Data freshness depends on Glassnode: derivatives liquidation metrics can lag spot price by hours, so the latest row time may be behind “now” even when downloads succeed.
- Robot sending is disabled by default: `liq_dataflow/core_config/settings.py` sets `IS_TESTING = True`.

## 5) Design

See `liq_dataflow/docs/design.md`.

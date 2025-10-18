# Feature Engineering Pipeline Manual

## Purpose
The standardized feature engineering pipeline keeps the FHMV feature store in sync with Glassnode market data. Each run performs a three-stage flow:
1. Download the latest BTC metrics from the Glassnode API.
2. Persist the raw, unaltered metrics to PostgreSQL for auditing.
3. Transform the raw series into production-ready features and write them into the dedicated feature store table.

The implementation lives in `src/feature_engineering/pipeline/standard_pipeline.py` and is designed for use from the command line, a scheduler, or any Python entrypoint.

## File Breakdown
- `pipeline/standard_pipeline.py` – Core orchestration classes (data fetcher, raw writer, feature calculator, pipeline wrapper).
- `config/default_config.yaml` – Feature-engineering defaults including Glassnode, database, and pipeline settings.
- `scripts/run_incremental_pipeline.py` – CLI wrapper that runs the incremental update mode.
- `scripts/run_full_pipeline.py` – CLI wrapper that executes the historical backfill mode.
- `__init__.py` – Exposes `FeatureEngineeringPipeline` for library usage (`from src.feature_engineering import FeatureEngineeringPipeline`).

Legacy modules (for example `engine.py` and `pipeline/feature_pipeline.py`) remain for backwards compatibility but new workflows should use the standardized pipeline above.

## Execution Guide
All commands are executed from the repository root. Activate your Python environment and export the `GLASSNODE_API_KEY` before running the pipeline. Custom configuration paths can be supplied via `--config`; otherwise the pipeline uses `src/data_management/default_config.yaml`.

### Incremental Update (default)
```bash
python -m src.feature_engineering.scripts.run_incremental_pipeline --verbose
```
This command detects the latest timestamp stored in `fe_feature_store`, downloads any missing raw data, stores it in `fe_market_data_raw`, and appends the engineered features.

To cap the incremental window manually:
```bash
python -m src.feature_engineering.scripts.run_incremental_pipeline --end 2024-05-01T00:00:00
```

### Full Historical Backfill
```bash
python -m src.feature_engineering.scripts.run_full_pipeline --verbose
```
By default the backfill purges existing rows before refilling both tables. Keep the current contents by passing `--keep`.

### Library Usage
```python
from src.feature_engineering import FeatureEngineeringPipeline

pipeline = FeatureEngineeringPipeline()
# Incremental update
pipeline.run_incremental()
# Historical backfill without purging existing rows
pipeline.run_backfill(purge_existing=False)
```

The returned dictionaries include the number of raw and feature rows written by each execution.

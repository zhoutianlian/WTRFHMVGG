# Feature Engineering Scripts

This folder contains entry points for running the pipeline and maintenance tasks.

Recommended runners
- `run_full_pipeline.py`: Full historical update. Downloads data, preprocesses, computes all features, persists to DB, and generates a dashboard.
- `run_incremental_pipeline.py`: Incremental update since the last timestamp, with the same end-to-end flow.

Utilities
- `update_database_doc.py`: Refreshes `src/data_management/database_schema_documentation.md` with a live snapshot of rows and time ranges per table.

Maintenance (advanced)
- `run_plie_full.py`: Standalone PLIE recomputation from `btc_10min_liquidation` (pipeline now covers PLIE; use for debugging only).
- `backfill_plie_real.py`: Backfills PLIE-related columns in `btc_plie` over a specified window.
- `backfill_features_by_category.py`: Ensures feature schema and backfills features over the full processed-data window.
- `generate_plie_dashboard.py`: Uses the legacy database testing suite to produce a PLIE-only dashboard (superseded by new visualizers).
- `ensure_feature_data.py`: Ensures table schemas and triggers a category backfill.

Notes
- The recommended way to run the pipeline is via `run_full_pipeline.py` or `run_incremental_pipeline.py`.
- For visualization of feature tables, prefer the new data-management visualizers under `src/data_management/feature_visualization` which read directly from the DB and generate a category index page.

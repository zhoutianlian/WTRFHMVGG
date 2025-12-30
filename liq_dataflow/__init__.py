"""
liq_dataflow

Package entrypoint for the liquidations dataflow pipeline.

This project previously relied on adding `liq_dataflow/` to `PYTHONPATH` and
using imports like `from core_config.settings import DATA_DIR`.

Now it is a normal Python package so you can run from the repo root with:
`python -m liq_dataflow.scripts.run_trf_new_hourly ...`.
"""


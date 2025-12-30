#!/usr/bin/env python3
from __future__ import annotations

import argparse
from btc_diff import PipelineConfig, run_pipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Detect extreme forecast-error periods (state-conditional, causal).")
    p.add_argument("--input", required=True, help="Input CSV with time, price, mu_mix, hmm_state.")
    p.add_argument("--output_dir", required=True, help="Output directory.")
    p.add_argument("--config", default=None, help="Optional config JSON.")
    args = p.parse_args()

    cfg = PipelineConfig.from_json(args.config) if args.config else PipelineConfig()
    artifacts = run_pipeline(args.input, args.output_dir, cfg)

    print("Wrote artifacts:")
    for k, v in artifacts.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

    """
    cd btc_diff_project_v2

    pip install -r requirements.txt
    python run_pipeline.py --input ../liq_exp_moe/predictions/moe_exp.csv --output_dir ./output --config config.json

    python -m btc_diff.visualization --records output/period_records_full.csv.gz --out output/diff_price_view.html

    """

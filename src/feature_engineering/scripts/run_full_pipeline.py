#!/usr/bin/env python3
"""CLI entry point for the standardized historical backfill pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.feature_engineering.pipeline.standard_pipeline import FeatureEngineeringPipeline

    parser = argparse.ArgumentParser(description="Run full historical feature backfill")
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to configuration file (defaults to data_management/default_config.yaml)",
    )
    parser.add_argument(
        "--keep",
        dest="purge",
        action="store_false",
        help="Keep existing rows instead of purging raw/feature tables before backfill",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output",
    )
    args = parser.parse_args()

    configure_logging(args.verbose)

    pipeline = FeatureEngineeringPipeline(config_path=args.config_path)
    result = pipeline.run_backfill(purge_existing=args.purge)

    print("\nRaw data fetched:", result.get("raw_rows", 0))
    print("Raw rows added to", pipeline.raw_writer.table, ":", result.get("raw_rows_added", 0))
    print("Raw table total rows:", result.get("raw_rows_total", 0))

    print("\nFeature rows processed:", result.get("feature_rows", 0))
    print("Feature rows added to", pipeline.feature_writer.table, ":", result.get("feature_rows_added", 0))
    print("Feature table total rows:", result.get("feature_rows_total", 0))

    summary = result.get("feature_column_counts", {}) or {}
    if summary:
        print("\nFeature column non-null counts (full run):")
        for column, count in summary.items():
            print(f"  {column}: {count}")

    print()
    print(json.dumps({"success": True, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

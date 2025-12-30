from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .config import FeatureConfig
from .config_io import load_feature_engineering_config
from .features import (
    build_feature_matrix,
    compute_difference_features,
    compute_liquidation_features,
    compute_price_features,
    compute_state_features,
    default_fhmv_feature_columns,
    resample_to_decision_bars,
)


def _infer_format(out_path: str, fmt: Optional[str]) -> str:
    if fmt is not None:
        return fmt
    p = out_path.lower()
    if p.endswith(".parquet"):
        return "parquet"
    return "csv"


def _write_df(df: pd.DataFrame, out_path: str, fmt: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(out_path, index=False)
    elif fmt == "csv":
        df.to_csv(out_path, index=False)
    else:
        raise ValueError(f"Unsupported format: {fmt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to input CSV (period_records-like)")
    ap.add_argument("--out", required=True, help="Output path (.csv or .parquet)")
    ap.add_argument("--config", default=None, help="Path to feature engineering JSON config")
    ap.add_argument("--level", choices=["base", "decision"], default=None, help="Output frequency level")
    ap.add_argument("--format", choices=["csv", "parquet"], default=None, help="Output format (default inferred from --out)")
    ap.add_argument("--only_model_features", action="store_true", help="Output only default FHMV feature_cols + price")
    args = ap.parse_args()

    cfg = FeatureConfig()
    out_cfg: Dict[str, Any] = {}
    if args.config:
        cfg, out_cfg = load_feature_engineering_config(args.config)

    level = args.level or str(out_cfg.get("level", "decision"))
    if level not in {"base", "decision"}:
        raise ValueError("Config 'output.level' must be one of: base, decision.")

    fmt = _infer_format(args.out, args.format or out_cfg.get("format", None))

    raw_df = pd.read_csv(args.csv)
    df_base, bar_minutes = build_feature_matrix(raw_df, cfg)

    if level == "base":
        df_out = df_base.copy()
    else:
        df_dec = resample_to_decision_bars(df_base, bar_minutes=bar_minutes, decision_minutes=cfg.decision_minutes)
        df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=cfg.decision_minutes, cfg=cfg)
        df_dec = compute_liquidation_features(df_dec, bar_minutes=cfg.decision_minutes, cfg=cfg)
        df_dec = compute_state_features(df_dec, bar_minutes=cfg.decision_minutes, cfg=cfg)
        df_dec = compute_difference_features(df_dec, bar_minutes=cfg.decision_minutes, cfg=cfg)
        df_out = df_dec.set_index("time")

    if bool(args.only_model_features or out_cfg.get("only_model_features", False)):
        cols = default_fhmv_feature_columns(df_out)
        keep = ["price"] + cols
        df_out = df_out.dropna(subset=["price"]).copy()
        df_out = df_out[[c for c in keep if c in df_out.columns]].copy()

    # Always write with explicit 'time' column.
    out_df = df_out.reset_index()
    if "index" in out_df.columns and "time" not in out_df.columns:
        out_df = out_df.rename(columns={"index": "time"})

    _write_df(out_df, args.out, fmt=fmt)
    print(f"Wrote features: {args.out} (level={level}, format={fmt})")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import pandas as pd
from pathlib import Path

from .config import PipelineConfig
from .config_io import load_pipeline_config
from .backtest import backtest_monthly_retrain
from .features import (
    build_feature_matrix,
    compute_difference_features,
    compute_liquidation_features,
    compute_price_features,
    compute_state_features,
    default_fhmv_feature_columns,
    resample_to_decision_bars,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to period_records CSV")
    ap.add_argument("--start", default=None, help="Start time (ISO)")
    ap.add_argument("--end", default=None, help="End time (ISO)")
    ap.add_argument("--config", default=None, help="Pipeline JSON config (feature + optional fhmv/settings). See ./configs/feature_engineering.example.json")
    ap.add_argument("--out_features", default=None, help="Optional: save engineered features (.csv or .parquet)")
    ap.add_argument("--out_signals", default="signals.parquet", help="Output signals parquet")
    ap.add_argument("--out_trades", default="trades.parquet", help="Output trades parquet")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    cfg = PipelineConfig()  # edit defaults in config.py
    out_cfg = {}
    if args.config:
        print(f"Loading pipeline config: {args.config}")
        cfg, out_cfg = load_pipeline_config(args.config)

    if args.out_features:
        level = str(out_cfg.get("level", "decision"))
        only_model = bool(out_cfg.get("only_model_features", False))

        if level == "base":
            df_feat, _ = build_feature_matrix(df, cfg.feature)
        elif level == "decision":
            df_base, bar_minutes = build_feature_matrix(df, cfg.feature)
            df_dec = resample_to_decision_bars(df_base, bar_minutes=bar_minutes, decision_minutes=cfg.feature.decision_minutes)
            df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_liquidation_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_state_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_difference_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_feat = df_dec.set_index("time")
        else:
            raise ValueError("Config 'output.level' must be one of: base, decision.")

        if args.start is not None:
            start = pd.to_datetime(args.start, utc=True)
            df_feat = df_feat.loc[df_feat.index >= start]
        if args.end is not None:
            end = pd.to_datetime(args.end, utc=True)
            df_feat = df_feat.loc[df_feat.index <= end]

        if only_model:
            cols = default_fhmv_feature_columns(df_feat)
            keep = ["price"] + cols
            df_feat = df_feat.dropna(subset=["price"]).copy()
            df_feat = df_feat[[c for c in keep if c in df_feat.columns]].copy()

        out_df = df_feat.reset_index()
        Path(args.out_features).parent.mkdir(parents=True, exist_ok=True)
        if args.out_features.endswith(".parquet"):
            out_df.to_parquet(args.out_features, index=False)
        else:
            out_df.to_csv(args.out_features, index=False)
        print(f"Saved features: {args.out_features} (level={level}, only_model_features={only_model})")

    res = backtest_monthly_retrain(df, cfg, start_time=args.start, end_time=args.end)

    res.signals.to_parquet(args.out_signals)
    res.trades.to_parquet(args.out_trades)
    print("Summary:")
    for k, v in res.summary.items():
        print(f"  {k}: {v}")
    print(f"Wrote: {args.out_signals}, {args.out_trades}")

if __name__ == "__main__":
    main()

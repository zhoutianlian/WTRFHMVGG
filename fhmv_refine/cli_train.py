from __future__ import annotations

import argparse
import logging
import sys
import pandas as pd
from pathlib import Path

from .config import PipelineConfig
from .config_io import load_pipeline_config
from .features import (
    build_feature_matrix,
    compute_difference_features,
    compute_liquidation_features,
    compute_price_features,
    compute_state_features,
    default_fhmv_feature_columns,
    resample_to_decision_bars,
)
from .trainer import train_once

def setup_logging(log_path: str) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(stream=sys.stdout),
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to period_records CSV")
    ap.add_argument("--asof", required=True, help="As-of timestamp in ISO (UTC recommended)")
    ap.add_argument("--out", required=True, help="Output artifact path (.pkl)")
    ap.add_argument("--config", default=None, help="Pipeline JSON config (feature + optional fhmv/settings). See ./configs/feature_engineering.example.json")
    ap.add_argument(
        "--train_lookback_days",
        type=int,
        default=None,
        help="Override training lookback window (days). Use 0 to use all history before --asof (still embargoes the last horizon).",
    )
    ap.add_argument("--out_features", default=None, help="Optional: save engineered features (.csv or .parquet)")
    ap.add_argument("--log_path", default="log/train.log", help="Log file path (default: log/train.log)")
    args = ap.parse_args()

    setup_logging(args.log_path)
    logger = logging.getLogger("fhmv_refine.cli_train")

    logger.info("Reading CSV: %s", args.csv)
    df = pd.read_csv(args.csv)
    logger.info("Loaded raw rows=%d cols=%d", len(df), len(df.columns))

    cfg = PipelineConfig()  # edit defaults in config.py or extend to YAML if desired
    out_cfg = {}
    if args.config:
        logger.info("Loading pipeline config: %s", args.config)
        cfg, out_cfg = load_pipeline_config(args.config)
        logger.info(
            "Feature config loaded: bar_minutes=%s decision_minutes=%s horizon_minutes=%s",
            cfg.feature.bar_minutes,
            cfg.feature.decision_minutes,
            cfg.feature.horizon_minutes,
        )
        logger.info("FHMV engine mode: %s", getattr(cfg.fhmv, "engine", "slow"))

    if args.train_lookback_days is not None:
        cfg.training.train_lookback_days = int(args.train_lookback_days)
        logger.info("Training lookback override: train_lookback_days=%d", int(cfg.training.train_lookback_days))

    if args.out_features:
        logger.info("Feature export enabled: %s", args.out_features)
        level = str(out_cfg.get("level", "decision"))
        only_model = bool(out_cfg.get("only_model_features", False))

        if level == "base":
            logger.info("Building base-bar features...")
            df_feat, _ = build_feature_matrix(df, cfg.feature)
        elif level == "decision":
            logger.info("Building base-bar features...")
            df_base, bar_minutes = build_feature_matrix(df, cfg.feature)
            logger.info("Resampling base=%dmin -> decision=%dmin...", bar_minutes, cfg.feature.decision_minutes)
            df_dec = resample_to_decision_bars(df_base, bar_minutes=bar_minutes, decision_minutes=cfg.feature.decision_minutes)
            df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_liquidation_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_state_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_dec = compute_difference_features(df_dec, bar_minutes=cfg.feature.decision_minutes, cfg=cfg.feature)
            df_feat = df_dec.set_index("time")
        else:
            raise ValueError("Config 'output.level' must be one of: base, decision.")

        if only_model:
            logger.info("Keeping only default model feature columns + price")
            cols = default_fhmv_feature_columns(df_feat)
            keep = ["price"] + cols
            df_feat = df_feat.dropna(subset=["price"]).copy()
            df_feat = df_feat[[c for c in keep if c in df_feat.columns]].copy()

        out_df = df_feat.reset_index()
        if args.out_features.endswith(".parquet"):
            Path(args.out_features).parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(args.out_features, index=False)
        else:
            Path(args.out_features).parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(args.out_features, index=False)
        logger.info("Saved features: %s (level=%s, only_model_features=%s)", args.out_features, level, only_model)

    try:
        logger.info("Starting training asof=%s", args.asof)
        art = train_once(raw_df=df, cfg=cfg, asof_time=pd.to_datetime(args.asof, utc=True))
        logger.info("Training complete. Saving artifact: %s", args.out)
        art.save(args.out)
        logger.info("Saved artifact: %s", args.out)
        logger.info("Logs written to: %s", args.log_path)
    except Exception:
        logger.exception("Training failed")
        raise

if __name__ == "__main__":
    main()

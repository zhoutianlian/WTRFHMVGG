from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def merge_to_10min_with_ffill(
    df_10m: pd.DataFrame,
    df_other: pd.DataFrame,
    *,
    time_col: str = "time",
    price_col: str = "price",
) -> pd.DataFrame:
    left = df_10m[[time_col, price_col]].copy()
    right = df_other.copy()

    left[time_col] = pd.to_datetime(left[time_col], utc=True)
    right[time_col] = pd.to_datetime(right[time_col], utc=True)

    left = left.sort_values(time_col).drop_duplicates(subset=time_col, keep="last")
    right = right.sort_values(time_col).drop_duplicates(subset=time_col, keep="last")

    if price_col in right.columns:
        right = right.drop(columns=[price_col])

    return pd.merge_asof(left, right, on=time_col, direction="backward")


def build_btc_price_lld_10m(
    *,
    features_rpn_path: Path,
    price_10m_path: Path,
    output_path: Path,
) -> Path:
    df_features = pd.read_csv(features_rpn_path)
    df_price = pd.read_csv(price_10m_path)

    required_feature_cols = [
        "time",
        "fll_cwt_kf",
        "fsl_cwt_kf",
        "risk_priority_number",
        "diff_ls_cwt_kf",
        "total_ls_cwt_kf",
        "diff_dom_ls_cwt_kf",
    ]
    missing = [c for c in required_feature_cols if c not in df_features.columns]
    if missing:
        raise ValueError(f"Missing required feature columns in {features_rpn_path}: {missing}")

    df_features = df_features[required_feature_cols].copy()

    required_price_cols = ["time", "price"]
    missing_p = [c for c in required_price_cols if c not in df_price.columns]
    if missing_p:
        raise ValueError(f"Missing required price columns in {price_10m_path}: {missing_p}")

    df_price = df_price[required_price_cols].copy()

    merged = merge_to_10min_with_ffill(df_price, df_features, time_col="time", price_col="price")
    merged = merged.dropna().reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return output_path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    root = _repo_root()

    parser = argparse.ArgumentParser(description="Build liq_pressure_hmm merged input CSV (BTC_price_lld_10m.csv).")
    parser.add_argument(
        "--features-rpn",
        type=Path,
        default=root / "liq_dataflow/data/features/features_rpn.csv",
        help="Input features CSV (features_rpn.csv).",
    )
    parser.add_argument(
        "--price-10m",
        type=Path,
        default=root / "liq_dataflow/data/raw/BTC_price_10m.csv",
        help="Input price CSV (BTC_price_10m.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "liq_pressure_hmm/input/BTC_price_lld_10m.csv",
        help="Output merged CSV path.",
    )
    args = parser.parse_args(argv)

    build_btc_price_lld_10m(features_rpn_path=args.features_rpn, price_10m_path=args.price_10m, output_path=args.output)
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


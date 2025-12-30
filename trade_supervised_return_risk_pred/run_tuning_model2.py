"""
run_tuning_model2.py

Walk-forward tuning for Model 2.

Usage:
  python run_tuning_model2.py --input your_data.csv --out tuning_results_model2.csv

"""
import argparse
import pandas as pd

from btc_model2_supervised import Model2Config, tune_parameters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="tuning_results_model2.csv")
    ap.add_argument("--train_days", type=int, default=180)
    ap.add_argument("--test_days", type=int, default=30)
    ap.add_argument("--step_days", type=int, default=30)
    ap.add_argument("--refit_freq", default="1D")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    base_cfg = Model2Config()

    # Start small. Expand once you see stability.
    param_grid = {
        "train.lookback_days": [120, 180, 365],
        "train.half_life_days": [14, 30, 60],
        "mean.model_type": ["ridge", "huber"],
        "mean.ridge_alpha": [1.0, 5.0, 20.0],
        "risk.ridge_alpha": [1.0, 5.0, 20.0],
        "sizing.lambda_risk": [5.0, 10.0, 20.0],
        "exec.min_trade": [0.05, 0.10],
        "exec.u_min_bps": [0.5, 1.0],
        "exec.cooldown_bars": [1, 2],
        "exec.use_buckets": [False, True],
    }

    res = tune_parameters(
        df_raw=df,
        base_cfg=base_cfg,
        param_grid=param_grid,
        train_days=args.train_days,
        test_days=args.test_days,
        step_days=args.step_days,
        refit_freq=args.refit_freq,
        objective="min_sharpe",
        verbose=True,
    )

    res.to_csv(args.out, index=False)
    print("Wrote:", args.out)
    print(res.head(10))


if __name__ == "__main__":
    main()

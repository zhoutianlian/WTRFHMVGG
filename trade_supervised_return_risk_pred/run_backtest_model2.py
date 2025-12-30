"""
run_backtest_model2.py

Example runner for Model 2:
Supervised return + risk prediction -> mean-variance sizing

Usage:
  python run_backtest_model2.py --input your_data.csv --out bt_tape.csv --summary bt_summary.json

"""
import argparse
import json
import pandas as pd

from btc_model2_supervised import Model2Config, run_walkforward_backtest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with columns: time, price, hmm_state, kind (+ optional x/liquidations/posterior)")
    ap.add_argument("--out", default="bt_tape_model2.csv")
    ap.add_argument("--summary", default="bt_summary_model2.json")
    ap.add_argument("--refit_freq", default="1D")
    args = ap.parse_args()

    df = pd.read_csv(args.input)

    cfg = Model2Config()
    # override refit frequency if provided
    cfg = cfg.__class__(**{**cfg.__dict__, "train": cfg.train.__class__(**{**cfg.train.__dict__, "refit_freq": args.refit_freq})})

    bt, summ = run_walkforward_backtest(df, cfg, verbose=True)

    bt.to_csv(args.out, index=False)
    with open(args.summary, "w") as f:
        json.dump(summ, f, indent=2)

    print("Wrote:", args.out)
    print("Wrote:", args.summary)
    print("Summary:", summ)


if __name__ == "__main__":
    main()

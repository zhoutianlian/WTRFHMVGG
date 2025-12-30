"""
run_backtest_model1.py

Example runner for Model 1 backtest.

Usage:
  python run_backtest_model1.py --input your_data.csv --out bt_tape.csv

Notes:
- Input data should already be on a bar-close grid (10m or 30m).
- The runner will select 30m decision bars using the default FeatureConfig:
    minute in {0,30}
  If your timestamps are not aligned to these minutes, change decision_rule.

Outputs:
- bt_tape.csv: per-timestamp trade tape / equity curve
- bt_summary.json: summary metrics

"""
import argparse
import json
from dataclasses import replace
import pandas as pd

from btc_model1_policy import Model1Config, run_walkforward_backtest


def _apply_exposure_scale(cfg: Model1Config, scale: float) -> Model1Config:
    scale_f = float(scale)
    if not (0.0 < scale_f <= 1.0):
        raise ValueError("--exposure_scale must be in (0, 1].")

    # Scale discrete action buckets and bands. Keep ordering and remove duplicates after rounding.
    scaled_actions = sorted({round(float(a) * scale_f, 6) for a in cfg.policy.actions})
    if len(scaled_actions) == 0:
        raise ValueError("Scaled action set is empty.")
    if scaled_actions[0] != 0.0:
        scaled_actions = [0.0] + scaled_actions

    max_pos = float(scaled_actions[-1])
    super_hot_min = float(cfg.policy.super_hot_min) * scale_f
    super_cold_max = float(cfg.policy.super_cold_max) * scale_f

    # Keep min_trade <= smallest step so adjacent buckets remain reachable.
    steps = [b - a for a, b in zip(scaled_actions, scaled_actions[1:]) if (b - a) > 1e-12]
    min_step = float(min(steps)) if steps else float(cfg.policy.min_trade)
    min_trade = float(min(float(cfg.policy.min_trade), min_step))

    policy = replace(
        cfg.policy,
        actions=tuple(float(x) for x in scaled_actions),
        super_hot_min=float(max(0.0, min(super_hot_min, max_pos))),
        super_cold_max=float(max(0.0, min(super_cold_max, max_pos))),
        min_trade=min_trade,
        max_trade_per_bar=float(min(float(cfg.policy.max_trade_per_bar), max_pos)),
    )

    belief = replace(
        cfg.belief,
        conflict_buy_cap=float(min(float(cfg.belief.conflict_buy_cap) * scale_f, max_pos)),
        conflict_sell_cap=float(min(float(cfg.belief.conflict_sell_cap) * scale_f, max_pos)),
        mu_cap_min_pos=float(min(float(cfg.belief.mu_cap_min_pos), max_pos)),
    )

    return replace(cfg, policy=policy, belief=belief)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with columns: time, price, hmm_state, kind (+ optional liq/posterior)")
    ap.add_argument("--out", default="bt_tape.csv", help="Output CSV trade tape")
    ap.add_argument("--summary", default="bt_summary.json", help="Output summary JSON")
    ap.add_argument("--refit_freq", default="1D", help="Policy table refit frequency, e.g., 1D, 6H, 3D")
    ap.add_argument("--policy_mode", default="utility", choices=["utility", "belief", "hybrid"], help="Decision policy: utility, belief, or hybrid")
    ap.add_argument("--preset", default="baseline", choices=["baseline", "low_dd10"], help="Config preset")
    ap.add_argument("--exposure_scale", type=float, default=None, help="Optional global exposure scaling factor in (0,1]. Overrides preset.")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    cfg = Model1Config()

    # Presets + optional override (apply scaling exactly once).
    scale_to_apply = None
    if args.exposure_scale is not None:
        scale_to_apply = float(args.exposure_scale)
    elif args.preset == "low_dd10":
        # Empirically tuned on period_records_full.csv to keep max drawdown < 10% (long-only).
        # Uses macro trend filter + moderate exposure scaling (keeps baseline behavior intact).
        scale_to_apply = 0.595

    if scale_to_apply is not None:
        cfg = _apply_exposure_scale(cfg, scale_to_apply)

    if args.preset == "low_dd10":
        cfg = replace(
            cfg,
            policy=replace(
                cfg.policy,
                use_trend_filter=True,
            ),
        )

    bt, summary = run_walkforward_backtest(df, cfg, refit_freq=args.refit_freq, verbose=True, policy_mode=args.policy_mode)

    bt.to_csv(args.out, index=False)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)

    print("Wrote:", args.out)
    print("Wrote:", args.summary)
    print("Summary:", summary)


if __name__ == "__main__":
    main()
    """
    python run_backtest_model1.py --input ../liq_exp_diff/output/period_records_full.csv\
      --out ./output/bt_tape_low_dd10.csv \
      --summary ./output/bt_summary.json \
      --refit_freq 1D \
      --policy_mode hybrid \
      --preset low_dd10
    run_tuning_model1.py --input your_data.csv --out tuning_results.csv --train_days 180 --test_days 30 --step_days 30 --refit_freq 1D
    
    """

"""
run_tuning_model1.py

Walk-forward grid tuning for Model 1.

Usage:
  python run_tuning_model1.py --input your_data.csv --out tuning_results.csv

This script performs:
- decision bar selection (30m)
- rolling walk-forward splits
- parameter grid evaluation under multiple cost scenarios (base + stress)
- robust objective = worst-case Sharpe across cost scenarios

"""
import argparse
import pandas as pd

from btc_model1_policy import Model1Config, tune_parameters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with columns: time, price, hmm_state, kind (+ optional liq/posterior)")
    ap.add_argument("--out", default="tuning_results.csv", help="Output CSV of tuning results")
    ap.add_argument("--train_days", type=int, default=180)
    ap.add_argument("--test_days", type=int, default=30)
    ap.add_argument("--step_days", type=int, default=30)
    ap.add_argument("--refit_freq", default="1D")
    ap.add_argument("--policy_mode", default="utility", choices=["utility", "belief", "hybrid"], help="Decision policy: utility, belief, or hybrid")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    base_cfg = Model1Config()

    if args.policy_mode == "utility":
        # Small, production-friendly grid (expand gradually)
        param_grid = {
            "table.lookback_days": [120, 180, 365],
            "table.half_life_days": [14, 30, 60],
            "policy.gamma_risk": [2.0, 5.0, 10.0],
            "policy.min_trade": [0.05, 0.10],
            "policy.u_min_bps": [0.5, 1.0],
            "policy.cooldown_bars": [1, 2],
            "table.totalp_bins": [3, 5],
            "table.conf_lo": [0.55, 0.60, 0.65],
            "table.conf_hi": [0.80, 0.85, 0.90],
        }
    elif args.policy_mode == "belief":
        # Belief-policy grid: focus on turnover/cost controls and belief strength.
        param_grid = {
            "belief.kind_adj_high": [0.08, 0.10, 0.12],
            "belief.kind_adj_low": [-0.08, -0.10, -0.12],
            "belief.route_buy_strong": [0.05, 0.08, 0.10],
            "belief.route_sell_strong": [-0.05, -0.08, -0.10],
            "belief.entry_buy_bonus": [0.05, 0.08, 0.10],
            "belief.entry_sell_bonus": [-0.05, -0.08, -0.10],
            "belief.probe_step": [0.05, 0.10],
            "belief.probe_confirm_bars": [1, 2],
            "policy.min_trade": [0.05, 0.10],
            "policy.cooldown_bars": [1, 2, 3],
        }
    else:
        # Hybrid-policy grid: belief priors + empirical mu-cap + cost-aware gating.
        param_grid = {
            "belief.mu_cap_lo_bps": [-0.5, -1.0, -2.0],
            "belief.mu_cap_hi_bps": [0.0, 0.5, 1.0],
            "belief.mu_cap_min_pos": [0.10, 0.20, 0.30],
            "belief.target_smooth_half_life_bars": [3, 6, 12],
            "policy.u_min_bps": [0.5, 1.0, 2.0],
            "policy.min_trade": [0.05, 0.10],
            "policy.cooldown_bars": [1, 2, 3],
            "policy.max_trades_per_day": [3, 5],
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
        policy_mode=args.policy_mode,
    )

    res.to_csv(args.out, index=False)
    print("Wrote:", args.out)
    print(res.head(10))


if __name__ == "__main__":
    main()

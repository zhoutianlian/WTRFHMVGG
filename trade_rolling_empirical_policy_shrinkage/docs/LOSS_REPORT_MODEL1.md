# Model 1 — Loss Analysis & DD<10 Resolution (trade_rolling_empirical_policy_shrinkage)

This report analyzes the backtest artifacts produced by:
- `trade_rolling_empirical_policy_shrinkage/output/bt_tape.csv`
- `trade_rolling_empirical_policy_shrinkage/output/bt_summary.json`

and documents the implemented changes + a low drawdown preset that targets **max drawdown < 10%**.

---

## 1) Baseline results (your last run)

From `trade_rolling_empirical_policy_shrinkage/output/bt_summary.json`:

- Total return: **+118.15%** (final equity 2.18)
- Sharpe: **0.826**
- Max drawdown: **-27.85%**
- Avg trades/day: **0.47**
- Turnover sum: **253.5**
- Cost paid: **10.14%**

This strategy is profitable but **risk is too high** for the requested **<10% max DD**.

> If you recently saw a much lower baseline return (e.g., ~0.8), it was due to a configuration regression
> (conflict caps accidentally enabled by default + probe-sell abort buy-back blocked by `u_min`). Baseline
> behavior is restored to match the original reference run (see Section 4.0).

---

## 2) Where losses happen (largest drawdown windows)

From `trade_rolling_empirical_policy_shrinkage/output/bt_tape.csv` (peak → trough):

1) **2022-03-28 → 2022-09-23: -27.85%**
   - Prolonged 2022 bear market.
   - Strategy remained net long (avg position ~0.26 in this window), and the long-only constraint makes it hard to avoid sustained losses without a macro/risk overlay.

2) **2021-09-07 → 2021-09-28: -25.18%**
   - Sharp selloffs inside an otherwise “up/neutral” liquidation regime mix.
   - Tail events (single 30m bars down up to ~-5%) were not de-risked fast enough due to cost-aware inertia.

3) **2022-02-10 → 2022-03-16: -15.51%**
   - Precursor drawdown before the main 2022 bear slide.

(There are additional ~-15% episodes in 2023, plus a late 2025 drawdown, but the above dominate max DD.)

---

## 3) The “critical logic” behind the losses

### 3.1 Biggest systematic PnL drain: (state=1, kind=low)

In the baseline tape, the worst (state, kind) group by realized PnL is:

- **(hmm_state=1, kind=low)**:
  - Bars: ~2219
  - Avg position: ~0.75
  - Avg forward return: ~-1.06 bps/bar (negative despite “super hot” state)
  - Realized PnL contribution: ~-14.0% equity (sum of `pnl`)

Interpretation:
- This is your belief-rule **E) dangerous “sell into strength”** regime: liquidation suggests upward pressure, but BTC underperforms expectation (`kind=low`) → hidden bearish force dominates.
- If we don’t reduce exposure here, we repeatedly take left-tail hits while holding a large long position.

### 3.2 Hard “super hot” bands can force high exposure

The policy defines super-hot as:
- (`state == 1` AND `kind != low`) OR (`state == 2` AND `kind == high`)

and it enforces a minimum position (by default 0.90). This creates two failure modes:
- **In conflict regimes (state 1/2 + kind low)** if the band is applied, it can prevent meaningful de-risking unless explicitly overridden.
- In some stress periods, the empirical `mu` is small/near-zero and cost-aware gating decides “don’t trade”, leaving the system holding high exposure into a crash bar.

### 3.3 Cost-aware gating + tail risk mismatch

The utility decision only “pays” to reduce position when mean/variance justify the turnover cost.
In multiple loss bars, **the predicted mean (`mu`) was not negative enough** to justify de-risking, but the realized next-bar return was strongly negative.

That is: the model is mean/variance-driven, while the losses are largely **tail-driven**.

### 3.4 Long-only structural limitation (2022)

Even with good liquidation/difference signals, a long-only policy that keeps any persistent exposure will struggle to keep max DD <10 across a full BTC bear market unless we:
- add a strong macro/risk overlay, and/or
- shrink overall exposure (risk budget), and/or
- allow hedging/shorting (not assumed here).

---

## 4) Changes implemented (resolution)

### 4.0 Baseline regression fix (restore original behavior)

Implemented in `trade_rolling_empirical_policy_shrinkage/btc_model1_policy.py`:

- **Conflict caps + downshift sell are now opt-in** (default off) so baseline stays unchanged.
- **Probe-sell lifecycle is preserved**: the “abort” buy-back is allowed to execute even when immediate utility gain is small (bypasses `u_min` only for probe-sell sequences / risk-reducing exits).

Implemented in `trade_rolling_empirical_policy_shrinkage/run_backtest_model1.py`:

- Fixed an `--exposure_scale` application bug (scaling is applied **exactly once**, even under presets).

### 4.1 Conflict caps + downshift de-risking (policy improvements)

Implemented in `trade_rolling_empirical_policy_shrinkage/btc_model1_policy.py`:

- **Conflict caps (treated as maximums, not targets)**:
  - Probe-buy (state 4/5 + kind high): cap max position (default 0.25 of “full”)
  - Probe-sell (state 1/2 + kind low): cap max position (default 0.50 of “full”) and **never add exposure** during this conflict
- **Downshift sell override** on transitions into state 4/5 (when kind != high) to reduce inertia.

These changes are meant to better reflect your priors:
- “sell into strength” must actually de-risk
- “probe buy” must stay small and be abortable
- transitions into down-pressure states need faster response than pure mean/variance gating

### 4.2 DD<10 preset via exposure scaling + trend filter (risk solution)

Implemented in `trade_rolling_empirical_policy_shrinkage/run_backtest_model1.py` as:

- `--preset low_dd10`
  - global exposure scaling (`~0.595x`) to reduce portfolio beta (keeps the baseline policy shape)
  - enable macro trend filter (EMA fast/slow of price):
    - cap max position in bear trend (default `0.10`)
    - cap max position in neutral trend (default `0.25`)
    - allow full (scaled) exposure in bull trend

This combination reduces exposure during long bear markets (the main DD driver) while keeping participation in bull regimes.

---

## 5) New results: low_dd10 backtest artifacts

From `trade_rolling_empirical_policy_shrinkage/output/bt_summary_low_dd10_trend_preset.json`:

- Total return: **+118.57%**
- Sharpe: **1.343**
- Max drawdown: **-9.93%** ✅
- Avg trades/day: **0.44**
- Turnover sum: **118.64**
- Cost paid: **4.75%**
- Avg position: **0.163**

Artifacts:
- Tape: `trade_rolling_empirical_policy_shrinkage/output/bt_tape_low_dd10_trend_preset.csv`
- Summary: `trade_rolling_empirical_policy_shrinkage/output/bt_summary_low_dd10_trend_preset.json`

---

## 6) How to run / tune the DD-return tradeoff

Run:

```bash
python trade_rolling_empirical_policy_shrinkage/run_backtest_model1.py \
  --input liq_exp_diff/output/period_records_full.csv \
  --out trade_rolling_empirical_policy_shrinkage/output/bt_tape_low_dd10.csv \
  --summary trade_rolling_empirical_policy_shrinkage/output/bt_summary_low_dd10.json \
  --refit_freq 1D \
  --policy_mode hybrid \
  --preset low_dd10
```

If you want more return (accepting higher DD), increase exposure:

- Increase `--exposure_scale` (overrides preset scaling) and re-check `max_drawdown`.
- If DD rises above 10%, tighten trend caps (lower `trend_cap_bear` / `trend_cap_neutral`) in `PolicyConfig`.

---

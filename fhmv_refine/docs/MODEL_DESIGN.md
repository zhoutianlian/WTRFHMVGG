# Model Design — FHMV6 Regimes → Market Status (12h-sticky, long-only)

## Goal
Convert liquidation-driven microstructure information into a tradeable **market status** that is:

- financially meaningful (linked to forward return distribution)
- continuous + smooth (score)
- stable (discrete status minimum duration ≥ 12h)
- strictly causal (no future data)
- retrainable monthly (30-day schedule)

## Architecture

### A) Feature layer (causal)
Inputs (at bar close t):
- liquidation stress/direction: `TotalP_eff` (`total_ls_cwt_kf`), `NetP_eff` (`diff_ls_cwt_kf`), `sdom` (`diff_dom_ls_cwt_kf`), `RPN` (`risk_priority_number`) → transforms `logTotalP`, `dom=|sdom|`, rolling robust z-scores
- liquidation micro-dynamics (optional): `fll_cwt_kf`, `fsl_cwt_kf` → KAMA spike features + (smoothed) ROC/ROC2
- HMM regime soft probabilities: `p_state_1..5` (+ entropy/confidence) and duration `age_in_state`
- MOE forecast: `mu_mix` (optional, recommended)
- difference regime: `x` (robust Kalman filtered error) and `kind` (hysteresis). This replaces the previous explicit Absorption feature; the difference block is used as the proxy signal for “ineffective pressure” / extremes.
- price action: momentum + realized volatility windows, plus Kalman slope + adaptive volatility

All rolling computations are trailing-only.

### B) FHMV (latent regime discovery)
Train FHMV on engineered features.
FHMV uses heavy-tailed Student-t mixture emissions and log-space inference to handle crypto tails robustly.

### C) Collapse to the 6 FHMVResearch regimes (FHMV6)
The model keeps the 6 regimes defined in `docs/FHMVResearch.ipynb`:

- `ST` (Stable Trend): strong/stable trend, low liquidation stress, low–moderate vol
- `VT` (Volatile Trend): strong trend with higher/expanding vol; liquidation bursts absorbed by trend
- `RC` (Range-bound/Consolidation): weak trend + mid vol; liquidation/RPN near neutral; CLAD-compatible context
- `RHA` (Reversal/High Absorption): conceptually “high absorption” (market resists/counter-move); implemented via a difference-feature proxy (not explicit `Abs`)
- `HPEM` (High Pressure/Extreme Move): conceptually “low absorption” (cascade / extreme move); implemented via a difference-feature proxy (not explicit `Abs`)
- `AMB` (Ambiguous): “known unknown” / conflicting feature constellation (no-trade zone)

Implementation note:
- During training, we compute probability-weighted feature profiles for each combined FHMV state (trend strength, volatility, liquidation stress, difference “extremeness” proxy, RPN bias) and assign each combined state to one of the 6 regimes via a score-based mapping.
- If `cfg.fhmv.num_final_regimes != 6`, the pipeline falls back to the generic clustering-based collapse.

### D) Financial meaning map (regime → return distribution)
For each final regime r (training window only):
- estimate mu_r = E[y | r]
- estimate CVaR_r = CVaR_5%(y | r)

At time t:
- Eret(t) = Σ p_r(t) * mu_r
- Risk(t) = Σ p_r(t) * |CVaR_r|
- score_raw(t) = Eret(t) / (Risk(t) + eps)

### E) Smooth continuous score + 12h sticky discrete status
- EMA smooth score with half-life 12h
- Discrete status with hysteresis and hard minimum duration of 12h:
  `BULL / NEUTRAL / BEAR / RISK_OFF`

Trading uses score+confidence to set long-only position.
If regime `AMB` is present, a high `p_AMB` can optionally force `pos=0` via `cfg.status.amb_prob_risk_off` (status remains sticky).

## Timing (no look-ahead)
At decision time t (bar close):
- features use data ≤ t
- difference x/kind is timestamped at event time (per design): uses realized return from [t-H, t] and mu_{t-H}
- trade executes at close P_t, held to P_{t+H}

## Monthly learning
Every 30 days:
- training window is last `train_lookback_days` ending at (T - horizon) (default: 365 days; set to 0 for all history)
- warm start from previous month to reduce compute

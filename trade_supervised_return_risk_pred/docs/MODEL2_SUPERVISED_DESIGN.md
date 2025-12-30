# Model 2 — Supervised Return + Risk Prediction → Mean-Variance Sizing (Production Design)

This model upgrades the policy from “empirical table decisions” (Model 1) to a **continuous supervised forecast of return and risk**, then converts it into a tradable position via **mean-variance sizing** plus production constraints.

It is designed to sit **on top of your existing pipeline**:

**Liquidations → HMM regimes → MOE forecast → Difference (x/kind) → Positioning**

and uses the same no-lookahead principles documented in your research:
- MOE / online rolling forecasting design fileciteturn0file1  
- causal event-time “difference” alignment design fileciteturn0file0  

---

## 1) Trading contract

**Cadence:** 30-minute decision bars (trade/rebalance on 30m closes)  
**Horizon:** next 30 minutes (1 decision bar forward)  
**Position:** long-only `position ∈ [0, 1]`

Forward return label:
\[
y_t = \frac{P_{t+30m}}{P_t} - 1
\]

At time `t` (bar close), the model must only use information that is known at `t`.

---

## 2) Inputs (what must be available at decision time)

### Required
- `time` (bar close timestamp)
- `price`
- `hmm_state ∈ {1..5}`
- `kind ∈ {high, medium, low}`

### Optional (model uses automatically if present)
Liquidations:
- `TotalP_eff`, `NetP_eff`, `RPN`

HMM posterior:
- `p_state_1..p_state_5` and/or `hmm_state_conf`

Difference:
- `x` (continuous latent error regime)

---

## 3) No-lookahead timing and why `x/kind` can be used

Your difference system timestamps the forecast error at **event time** so the feature is “past-only” at that timestamp:
\[
e(t)=r^{real}_{event}(t)-\mu_{used}(t)
\]
This makes `x(t)` and `kind(t)` legitimate decision-time features for predicting the next bar return. fileciteturn0file0

**Training cutoff at refit time `T`:**
only train on samples with labels fully known:
\[
t \le T - 30m
\]

This matches the online/no-lookahead discipline used for forecasting in your MOE design. fileciteturn0file1

---

## 4) Feature engineering

Model 2 uses **numeric** and **categorical** features.

### 4.1 Regime, duration, route (categorical)
- `hmm_state` (categorical; one-hot)
- `kind` (categorical; one-hot)
- `age_bucket` (categorical; one-hot)
- `situation = prev_state -> current_state` (categorical)
- `route_signature = prev2 -> prev -> current` (categorical, optional; high-cardinality)

Duration/persistence features:
- compute `episode_id`, `age_in_state`
- bucketize `age_in_state` into:
  - 0, 1–2, 3–5, 6–11, 12–23, 24+

### 4.2 Liquidation stress features (numeric)
Given your sign convention `NetP = P_eff_L - P_eff_S`:

- `logTotalP = log(1 + TotalP_eff)`  (intensity)
- `dom = |NetP_eff| / (TotalP_eff + eps)` (one-sidedness)
- `force_dir = -sign(NetP_eff)`  
  (+1 means upward forced buys; -1 means forced sells)
- `rpn_centered = RPN - 0.5`

### 4.3 HMM posterior features (numeric)
If `p_state_1..5` exist:
- `hmm_state_conf = max(p_i)`
- `posterior_entropy = -∑ p_i log p_i`

These are boundary-uncertainty signals.

### 4.4 Difference features (numeric + categorical)
- `kind` (categorical)
- `x` continuous (if available)
- derived:
  - `x_abs`, `x_pos`, `x_neg`

### 4.5 Price action features (numeric)
Use log price:
- `ret_30m = logp.diff()` (past return into t)
- momentum: `mom_w = logp - logp.shift(w)` for w in {2,6,24}
- realized vol: rolling std of `ret_30m` over same windows

---

## 5) Predictive models

Model 2 predicts:
- mean: \(\mu_t\)
- variance: \(\sigma^2_t\)

### 5.1 Mean model
A robust baseline:
- **Ridge regression** (fast, stable)  
Optional:
- **Huber regression** (robust to tails)

Inputs: all features above.

Target: `y_t` (clipped on train window to reduce tail impact).

### 5.2 Risk model (conditional variance)
Train on cross-fitted residuals:
1) Cross-fit mean model → out-of-fold predictions \(\hat{\mu}^{oof}_t\)
2) residuals: \(e_t = y_t - \hat{\mu}^{oof}_t\)
3) risk target: \(\log(e_t^2 + \epsilon)\)
4) fit Ridge on risk target using same features
5) predict:
\[
\widehat{\sigma^2_t}=\exp(\widehat{\log\sigma^2_t})
\]

Then apply a calibration multiplier so predicted var matches realized residual² scale in the training window.

---

## 6) Mean-variance sizing (long-only)

Base sizing:
\[
p^*_t = \mathrm{clip}\left(\frac{\mu_t}{\lambda \sigma^2_t}, 0, 1\right)
\]
where \(\lambda\) is a tunable risk-aversion parameter.

### 6.1 VaR-style cap (recommended)
Approximate 5% quantile under Gaussian assumption:
\[
q_{0.05}\approx \mu_t - 1.645 \sqrt{\sigma^2_t}
\]
If \(q_{0.05}<0\), cap position:
\[
p_t \le \frac{\mathrm{VaR\_budget}}{|q_{0.05}|}
\]

### 6.2 Hard super hot / super cold bands (must enforce)
Your constraints:
- super hot: `state==1 OR (state==2 AND kind==high)` ⇒ `p ≥ 0.90`
- super cold: `state==4 OR (state==5 AND kind==low)` ⇒ `p ≤ 0.10`

Implementation:
- apply after sizing via min/max projection
- optionally use posterior probability thresholds instead of hard state

---

## 7) Execution controls (turnover discipline)

Production constraints:
- trade frequency 0–5/day
- typical trade size 5%–75%

Controls:
- `min_trade`: do not trade |Δp| below this
- `u_min_bps`: require minimum expected benefit before trading
- `max_trade_per_bar`: cap |Δp| per bar
- `cooldown_bars`: skip trading for N bars after a trade (unless forced by hard band)

Optional:
- snap `target_position` to discrete buckets (0, .10, .25, .50, .75, .90, 1.00) to reduce churn.

---

## 8) Parameter tuning (walk-forward + cost stress)

Use walk-forward splits:
- train: 180d
- test: 30d
- step: 30d
- refit within test: daily (`refit_freq=1D`)

Evaluate each configuration under multiple cost scenarios:
- base: 2 bps fee + 2 bps slippage
- stress: 4 + 4 bps

Objective: robust worst-case performance:
\[
\text{objective}=\min(\text{Sharpe}_{base}, \text{Sharpe}_{stress})
\]

Also inspect:
- turnover
- trades/day
- max drawdown
- regime-conditional behavior

---

## 9) Artifacts to store for auditability
For every refit time:
- mean model weights
- risk model weights
- feature schema (columns, encoders)
- risk calibration multiplier
- training window metadata

This makes live trading reproducible and debuggable.

---

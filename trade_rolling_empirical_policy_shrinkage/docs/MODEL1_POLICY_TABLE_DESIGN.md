# Model 1 — Rolling Policy Table with Hierarchical Shrinkage (Production Design)

**Target asset:** BTC perpetual futures  
**Decision cadence:** 30 minutes (trade/rebalance on 30m closes)  
**Positioning:** long-only, `position ∈ [0, 1]`  
**Goal:** map your regime stack (HMM + difference + routes + liquidation intensity + posterior confidence) into a tradable, cost-aware position policy.

This document is a **design spec** (math + mechanics + data timing) for implementation in `btc_model1_policy.py`.

---

## 0) Strict timing & no-lookahead contract

Let `t` denote a **30-minute decision timestamp** (bar close).

- Information available at `t`:
  - `hmm_state(t)` and (optional) `p_state_1..p_state_5` / `hmm_state_conf(t)`
  - liquidation features aligned to the bar close: `TotalP_eff(t), NetP_eff(t), RPN(t)`
  - your **difference regime** (`x(t)`, `kind(t)`) computed at *event time* (the bar close), so it is available for decisions made after the close
  - route features computed from the state history up to `t`

- Tradable PnL is earned over the next bar:
  \[
  y_t = \frac{P_{t+30m}}{P_t} - 1
  \]

- **Training cutoff rule** at refit time `T`: all training labels must satisfy `label_time ≤ T - 30m` (because `y_t` uses `P_{t+30m}`).

This is the only allowed timing if you want a strategy that is provably no-lookahead.

---

## 1) Inputs and feature transforms

### 1.1 Required columns (per bar close)
- `time` (timestamp)
- `price` (close)
- `hmm_state` (1..5)
- `kind` (`high | medium | low`)

### 1.2 Optional but strongly recommended columns
- `TotalP_eff`, `NetP_eff`, `RPN`
- `hmm_state_conf` **or** `p_state_1..p_state_5`

### 1.3 Liquidation transforms (stable features)
Define:
- `logTotalP = log(1 + TotalP_eff)`
- `dom = |NetP_eff| / (TotalP_eff + eps)` (one-sidedness)
- `force_dir = -sign(NetP_eff)` under your convention `NetP = L - S`
  - `NetP>0` → long liq dominates → forced sells → DOWN → `force_dir=-1`
  - `NetP<0` → short liq dominates → forced buys → UP → `force_dir=+1`
- `rpn_centered = RPN - 0.5` (optional)

### 1.4 Route features (regime route, persistence)
Computed on the 30m decision grid:

- `episode_id`: increments when `hmm_state` changes
- `age_in_state`: bars since episode start
- `prev_diff_state`: state of the previous episode
- `prev2_diff_state`: state before that
- `situation = prev_diff_state -> hmm_state`
- `route_signature = prev2_diff_state -> prev_diff_state -> hmm_state`
- `age_bucket`: discretization of `age_in_state`

Recommended `age_bucket` mapping:
- 0: age == 0
- 1: 1–2
- 2: 3–5
- 3: 6–11
- 4: 12–23
- 5: 24+

### 1.5 HMM posterior confidence
If `p_state_1..5` are present:
- `hmm_state_conf = max(p_state_i)`

The confidence controls **how much we trust deep route keys** and whether we blend with a soft-state estimate.

---

## 2) Core model: rolling empirical table

For each decision bar `t`, we build a **context** `c_t` and estimate:
- conditional mean \(\mu(c) = E[y_t | c_t=c]\)
- conditional variance \(v(c) = Var[y_t | c_t=c]\)

### 2.1 Context hierarchy (general → specific)
We define these levels:

- **L0:** `ALL`
- **L1:** `(S)` = `hmm_state`
- **L2:** `(S, K)` = `hmm_state × kind`
- **L3:** `(situation, K)`
- **L4:** `(situation, K, age_bucket)`
- **L5:** `(route_signature, K, age_bucket)`

### 2.2 Rolling recency weighting
At refit time `T`, with half-life `HL` days:
\[
w_i = \exp\left(-\ln 2 \cdot \frac{T - t_i}{HL}\right)
\]

Store weighted sufficient statistics per group:
- \(W=\sum w\)
- \(W2=\sum w^2\)
- \(S=\sum wy\)
- \(Q=\sum wy^2\)

Then:
- \(\hat{\mu}=S/W\)
- \(\hat{v}=\max(Q/W - \hat{\mu}^2,\epsilon)\)
- effective samples:
\[
n_{\text{eff}} = \frac{W^2}{W2}
\]

---

## 3) Hierarchical shrinkage (avoid sparse overfit)

For each level, we shrink child estimates toward a parent:

\[
\mu^* = \omega\hat{\mu} + (1-\omega)\mu^*_0
\]
\[
\omega = \frac{n_{\text{eff}}}{n_{\text{eff}} + \kappa_L}
\]

Variance shrinkage in log space:
\[
\log v^* = \omega\log \hat{v} + (1-\omega)\log v^*_0
\]

Recommended starting kappas:
- L1: 200
- L2: 300
- L3: 500
- L4: 800
- L5: 1200

(You will tune them with walk-forward.)

---

## 4) Liquidation intensity overlay (without exploding keys)

Rather than adding `TotalP` bins to every deep key, we use an **overlay**:

1) Build baseline mean at level L2: \(\mu^*(S,K)\)  
2) Bin `logTotalP` into `B` quantile bins within the training window  
3) Compute:
\[
\Delta\mu(S,K,bin)=\mu^*(S,K,bin)-\mu^*(S,K)
\]
4) At inference, final mean:
\[
\mu = \mu_{\text{deep}} + \Delta\mu(S,K,bin)
\]

This preserves interpretability and reduces sparsity.

---

## 5) HMM posterior mixing (boundary uncertainty control)

When confidence is low, we:
- restrict lookup depth to shallow estimates (e.g., L2 only)
- blend hard estimate with a soft mixture across states at L2:

Soft mean:
\[
\mu_{\text{soft}}(K) = \sum_i p_i \mu^*(S=i, K)
\]

Soft variance (law of total variance):
\[
v_{\text{soft}}(K)=\sum_i p_i\left(v_i + (\mu_i-\mu_{\text{soft}})^2\right)
\]

Mixing weight from confidence:
- if `conf ≤ conf_lo` ⇒ `w=0`
- if `conf ≥ conf_hi` ⇒ `w=1`
- else linear interpolation

Final:
\[
\mu = w\mu_{\text{hard}} + (1-w)\mu_{\text{soft}}
\]
(and same for variance)

---

## 6) Turning (mu, var) into a tradable target position

We choose from discrete buckets:
\[
\mathcal{A} = \{0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00\}
\]

### 6.1 Utility with risk + costs + churn penalty
For current position \(p_{t-1}\) and candidate action \(a\):
\[
U(a)=a\mu - \frac{\gamma}{2}a^2 v - c\cdot|a-p_{t-1}| - \eta(a-p_{t-1})^2
\]

- \(\gamma\): risk aversion
- \(c\): one-way cost in return units (bps/10000)
- \(\eta\): extra anti-churn penalty

Choose:
\[
a^*=\arg\max_{a\in\mathcal{A}} U(a)
\]

### 6.2 No-trade zone
Even if \(a^*\) differs from current:
- don’t trade if `|a* - p| < min_trade`
- don’t trade if `U(a*) - U(p) < u_min`

### 6.3 Hard super hot/cold bands
Your constraints:
- **Super hot:** `(state==1 AND kind!=low) OR (state==2 AND kind==high)` ⇒ position ≥ 0.90  
  (relax in the conflict regime `state==1 AND kind==low`)
- **Super cold:** `(state==4 AND kind!=high) OR (state==5 AND kind==low)` ⇒ position ≤ 0.10  
  (relax in the conflict regime `state==4 AND kind==high`)

Implementation: restrict action set before utility:
- super hot ⇒ `{0.90, 1.00}`
- super cold ⇒ `{0.00, 0.10}`

---

## 7) Parameter tuning (walk-forward, robust to costs)

### 7.1 Folds
Example:
- train: 180 days
- test: 30 days
- step: 30 days
- refit within test: daily

### 7.2 Robust objective
Evaluate each configuration under multiple cost scenarios:
- base: 2 bps fee + 2 bps slip
- stress: 4 bps + 4 bps

Objective = worst-case Sharpe across scenarios:
\[
\text{score}=\min(\text{Sharpe}_{base}, \text{Sharpe}_{stress})
\]

Add secondary constraints in selection:
- avg trades/day near 0–5
- turnover not excessive
- drawdown acceptable

---

## 8) Artifacts & auditability
A refit produces a `PolicyTable` object with:
- as_of timestamp
- train_start/train_end
- number of groups per level
- intensity bin edges

In production, you should store each refit artifact (parquet/pickle) with an as-of stamp for post-mortems.

---

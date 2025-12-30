Model Philosophy (Why this design fits your project)
This design is explicitly built to reflect your “Foundational Mechanism”:
Liquidations are forced flow → captured in NetP, TotalP, and HMM states.


Regime-entry matters → captured by situation.


Time-in-regime matters → captured by HSMM hazard overlay (p_exit).


Sometimes liquidation dominates, sometimes price dynamics dominate → captured by the learned gate.


Heavy tails + asymmetry → handled through regime/situation conditioning and conformal intervals.


This is a quant research architecture that is simultaneously:
economically interpretable,


statistically disciplined (online rolling, shrinkage, cross-fit gate),


and implementable at scale.


I have a model design

# BTC Futures Liquidation Regime Forecasting
## Duration‑Aware Mixture‑of‑Experts (HMM + Situation + HSMM‑Style Duration + Gate)
**Document type:** Formal model design & research specification  
**Asset:** BTC (futures/perps microstructure context)  
**Bar size:** 10 minutes  
**Forecast horizon:** 30 minutes (`H = 3` bars)  
**Training regime:** Online / no‑lookahead, rolling `365D` estimation  
**Primary output:** `E[y_t | info_t]` + uncertainty (intervals / quantiles)

---

## 0. Purpose & Research Goal

We aim to construct an **online forecasting model** that converts:

- **HMM liquidation regime state** `hmm_state ∈ {1..5}`
- **Situation** = `(prev_distinct_state → current_state)` (regime‑entry context)
- **Time‑in‑state / duration** (episode age)
- **Recent price action** (momentum + realized volatility)
- (Optionally) **liquidation intensity/dominance** (NetP, TotalP, RPN, etc.)

into:

- a forward return expectation  
  \[
  \mu_t := \mathbb{E}[y_t \mid \mathcal{I}_t]
  \]
- and uncertainty (scale, quantiles, predictive intervals)

under strict constraints:

- **No lookahead:** only information available at time `t` can be used for prediction at `t`.
- **Rolling estimation:** at time `T`, parameters/statistics use only data in `[T−365D, T)` (with horizon alignment).
- **Production‑friendly:** feasible at 10‑minute cadence, robust to sparsity across rare situations.

---

## 1. Market Microstructure & Financial Theory Foundation

### 1.1 Futures mechanics and why liquidations are predictive (sometimes)
At any instant, futures notional long = futures notional short (every long has a counterparty short).  
The real asymmetry comes from **constraints**:

- **High‑leverage speculators:** close to margin limits → most liquidation‑prone
- **Lower‑leverage trend traders:** slower to liquidate, discretionary
- **Hedgers / MMs:** closer to delta‑neutral; provide liquidity, manage inventory; earn spread/funding

When price moves, the wrong‑side leveraged cohort loses margin and becomes more fragile.

**Liquidations** are **forced** position closures that become **market orders** (aggressive liquidity takers). Therefore, liquidations behave like an observable proxy for **forced order flow** and can have direct price impact when large relative to market depth.

### 1.2 Long vs short liquidation causal direction (microstructure logic)
- Long liquidation occurs after price falls; it triggers **forced selling** → additional downward pressure.
- Short liquidation occurs after price rises; it triggers **forced buying** (cover) → additional upward pressure.

This produces **feedback loops**:
\[
\text{Price move} \rightarrow \text{Margin stress} \rightarrow \text{Liquidations} \rightarrow \text{Forced order flow} \rightarrow \text{Further price move}
\]

### 1.3 Leverage reservoir model (your conceptual anchor)
Interpret open leveraged positions as a “leverage reservoir”:

- Reservoir fills when traders build leveraged exposure.
- Price movement ruptures the reservoir on the wrong side:
  - mild leakage (manual reductions),
  - or catastrophic rupture (cascade).

Observable signatures:
- large `TotalP` (stress),
- one‑sided dominance (`dom` or RPN far from 0.5),
- elevated realized volatility,
- regime persistence.

### 1.4 Economic meaning of your empirical hypotheses
Your observed patterns imply two key statistical phenomena:

1) **Directional dominance / continuation**  
   When upward liquidation pressure dominates (short liquidations), immediate continuation probability rises.

2) **Duration‑dependent regime exit with violent reversal**  
   In “heavy” regimes, early bars often continue, but later the system exits sharply—consistent with:
   - exhaustion of forced buyers/sellers,
   - liquidity replenishment,
   - “washout” then repair.

This is a direct justification for adding **explicit duration dependence** (HSMM‑style) on top of the HMM state.

3) **Circular causality (reflexivity)**  
   Liquidations both respond to and influence price; thus the model must handle:
   - endogeneity,
   - nonstationary regime distributions,
   - heavy tails and asymmetry.

The architecture below explicitly addresses these via: regime conditioning + duration hazard + mixture-of-experts + distribution‑robust intervals.

---

## 2. Data Schema & Required Inputs

### 2.1 Required columns (must be preserved)
- `time` : timestamp
- `price`: close price
- `hmm_state`: integer in `{1,2,3,4,5}`

### 2.2 Optional (recommended) inputs
Liquidation features:
- `P_eff_L`: effective long liquidation pressure
- `P_eff_S`: effective short liquidation pressure

HMM confidence / soft assignments:
- `hmm_state_conf` (max posterior or similar)
- `p_state_1..p_state_5`

---

## 3. Feature Engineering: Definitions & Rationale

### 3.1 Return and target definitions
Let `P_t` be close price at time `t` (10‑minute bars).

- Log price:  
  \[
  \ell_t = \log(P_t)
  \]
- 10m log return:  
  \[
  r_t = \ell_t - \ell_{t-1}
  \]
- Forecast target (30m ahead, `H = 3`):  
  \[
  y_t = \ell_{t+H} - \ell_t = \log\left(\frac{P_{t+H}}{P_t}\right)
  \]

### 3.2 Liquidation pressure features
Given `P_eff_L` and `P_eff_S`:

- Net pressure (signed forced flow proxy):  
  \[
  \text{NetP}_t = P_{\text{eff},L,t} - P_{\text{eff},S,t}
  \]
- Total intensity (stress magnitude):  
  \[
  \text{TotalP}_t = P_{\text{eff},L,t} + P_{\text{eff},S,t}
  \]
- RPN (long dominance ratio):  
  \[
  \text{RPN}_t = \frac{P_{\text{eff},L,t}}{\text{TotalP}_t + \epsilon}
  \]
- Dominance ratio (one‑sidedness):  
  \[
  \text{dom}_t = \frac{|\text{NetP}_t|}{\text{TotalP}_t + \epsilon}
  \]
- Stabilizing transform:  
  \[
  \text{logTotalP}_t = \log(1+\text{TotalP}_t)
  \]

**Economic interpretation**
- `TotalP` ≈ “how much forced deleveraging stress exists”
- `dom` / `RPN` ≈ “how one‑sided the forced flow is”
- `NetP` ≈ “direction of forced flow”

These match your “pressure up/down + intensity” framing.

### 3.3 HMM regimes (given, not re‑estimated)
We assume the 5‑state HMM is already trained on liquidation features.
Interpretation you want:

- **State 1:** heavy up‑pressure (short‑liq dominated → forced buys)
- **State 2:** mild up‑pressure
- **State 3:** neutral
- **State 4:** heavy down‑pressure (long‑liq dominated → forced sells)
- **State 5:** mild down‑pressure

### 3.4 Episode, duration, and “situation” features (key novelty)

#### 3.4.1 Episode definition
An **episode** is a maximal contiguous segment where `hmm_state` is constant.

- `episode_id` increments when state changes.
- `age_in_state` is the number of bars since episode entry (0 at entry).

#### 3.4.2 Previous distinct state and situation
Let `prev_distinct_state_t` be the state of the previous episode.

Define situation as:
\[
\text{situation}_t = (\text{prev\_distinct\_state}_t \rightarrow S_t)
\]

All bars in the episode share the same situation label.

#### 3.4.3 Why situation matters (statistical explanation)
Even conditioning on `S_t`, the distribution of future returns is mixture‑like:
\[
p(y_t \mid S_t) = \sum_{p} p(y_t \mid \text{situation}=(p\to S_t))\cdot p(p\mid S_t)
\]
Situation de‑mixes this distribution, reducing heterogeneity and improving stability.

#### 3.4.4 Episode entry bar treatment
For descriptive per‑bar stats you excluded entry bars because returns straddle a regime change.
For forecasting we **keep entry bars**, but allow them to have their own age bucket (`age=0`) so entry dynamics are learned explicitly.

### 3.5 Price‑action features (expert B)
We require a “non‑liquidation” baseline of how price behaves given recent path.

Suggested features (all online):
- Momentum:
  - `mom_1h = logp - logp.shift(6)`
  - `mom_3h = logp - logp.shift(18)`
  - `mom_12h = logp - logp.shift(72)`
- Realized volatility (rolling std of 10m returns):
  - `vol_1h = std(r_10m over 6 bars)`
  - `vol_3h = std(r_10m over 18 bars)`
  - `vol_12h = std(r_10m over 72 bars)`
- Optional:
  - short-term reversal `r_10m`, `r_10m.shift(1)`
  - volatility-of-vol, range-based estimators, etc.

---

## 4. Mathematical Model Theory

### 4.1 The core prediction objective
At time `t`, given information set \(\mathcal{I}_t\) (everything known at time `t`), predict:
\[
\mu_t = \mathbb{E}[y_t \mid \mathcal{I}_t]
\]

Here \(\mathcal{I}_t\) includes:
- current HMM state \(S_t\),
- situation \((p\to S_t)\),
- duration \(a_t\) (age in state),
- liquidation stress features (if available),
- price-action features.

### 4.2 HMM vs HSMM: duration mathematics

#### 4.2.1 HMM duration limitation
In a standard HMM, durations in a state are geometric:
\[
\Pr(D=d \mid S=i) = (1-p_{ii})^{d-1}p_{ii}
\]
So the hazard is constant:
\[
h_i(a)=\Pr(\text{exit at next step}\mid \text{still in }i \text{ at age }a)=1-p_{ii}
\]
This is inconsistent with “after some time in heavy state, exit becomes likely”.

#### 4.2.2 HSMM explicit duration
In an HSMM, each state \(i\) has a duration distribution \(f_i(d)\).  
Define survival \(S_i(a)=\Pr(D>a)\) and hazard:
\[
h_i(a)=\Pr(D=a+1 \mid D>a)=\frac{f_i(a+1)}{S_i(a)}
\]
This allows hazard to increase with age (exhaustion) or decrease (stabilization).

### 4.3 Practical HSMM‑style overlay (without refitting emissions)
We implement an HSMM overlay by learning:
\[
p_{\text{exit}}(t) = \Pr(\text{exit within next }H \mid S_t,\ a_t,\ x^{\text{stress}}_t)
\]
where:
- \(a_t\) is age in state,
- \(x^{\text{stress}}_t\) includes `logTotalP`, `dom`, `vol_1h`, `hmm_state_conf`, etc.

This is a **discrete-time hazard model** for exit-within-horizon.

### 4.4 Mixture-of-experts formalism
We use two experts:

- Liquidation expert produces \(p(y_t \mid \text{liq info})\) with mean \(\mu_{\text{liq}}(t)\)
- Price expert produces \(p(y_t \mid \text{price info})\) with mean \(\mu_{\text{px}}(t)\)

Gate produces mixture weight:
\[
w_t = \Pr(\text{liq dominates} \mid z_t)
\]
for some gating features \(z_t\).

Final predictive distribution (conceptually):
\[
p(y_t \mid \mathcal{I}_t)=w_t p_{\text{liq}}(y_t)+(1-w_t)p_{\text{px}}(y_t)
\]
Mean:
\[
\mu_t = w_t\mu_{\text{liq}}(t) + (1-w_t)\mu_{\text{px}}(t)
\]

---

## 5. Model Architecture (Refined, Detailed)

### 5.1 Components overview
**Inputs at time t**
- Regime:
  - `hmm_state` or soft state probs
  - `situation`
  - `age_in_state`, `age_bucket`
- Liquidation stress (optional):
  - `logTotalP`, `dom`, `NetP`, `RPN`
- Price-action:
  - momentum and realized vol features

**Outputs**
- `mu_liq(t)` : liquidation expert mean forecast
- `mu_px(t)`  : price expert mean forecast
- `w(t)`      : gate weight
- `mu_mix(t)` : final mean forecast
- uncertainty: scale and/or conformal intervals

### 5.2 Expert A: Duration-aware liquidation/situation expert
This expert is designed to encode your hypotheses:
- early in heavy up/down → continuation
- later in heavy up/down → violent exit/repair

We implement a two-mode decomposition:

#### 5.2.1 Define an “exit soon” event
Let `exit_next_H(t)=1` if the HMM state changes at least once in the next H bars:
\[
\text{exit\_next\_H}_t=\mathbf{1}\left(\exists h\in\{1..H\}: S_{t+h}\neq S_t\right)
\]
This is used only for training (it requires future states).

#### 5.2.2 Hazard model (HSMM overlay)
Fit a probabilistic classifier (baseline logistic regression):
\[
p_{\text{exit}}(t)=\Pr(\text{exit\_next\_H}_t=1 \mid S_t,\ a_t,\ x^{\text{stress}}_t)
\]
Feature candidates:
- `age_in_state`
- `vol_1h` (proxy for turbulence)
- `logTotalP`, `dom` (stress and one-sidedness)
- `hmm_state_conf` (boundary uncertainty)
Options:
- separate hazard model per state (recommended)
- or single model with state one-hot

#### 5.2.3 Conditional return models: stay vs exit
We estimate:
\[
\mu_{\text{stay}}(t)=\mathbb{E}[y_t\mid \text{situation}_t,\ \text{age_bucket}_t,\ \text{exit}=0]
\]
\[
\mu_{\text{exit}}(t)=\mathbb{E}[y_t\mid \text{situation}_t,\ \text{age_bucket}_t,\ \text{exit}=1]
\]

Then liquidation expert mean is:
\[
\mu_{\text{liq}}(t)=(1-p_{\text{exit}}(t))\mu_{\text{stay}}(t)+p_{\text{exit}}(t)\mu_{\text{exit}}(t)
\]

**Interpretation**
- If exit hazard is low → continuation regime statistics dominate.
- If exit hazard is high → exit/repair dynamics dominate.

#### 5.2.4 Hierarchical shrinkage for sparse situations
Some situations are rare. Use hierarchical pooling:

Levels (most specific → most general):
1. (situation, age_bucket, exit)
2. (state, age_bucket, exit)
3. (state, exit)
4. (exit)
5. global

Shrink local mean \(\hat{\mu}\) toward parent mean \(\mu_0\):
\[
\mu^* = \frac{n}{n+\kappa}\hat{\mu} + \frac{\kappa}{n+\kappa}\mu_0
\]
where `n` is sample count and \(\kappa\) is a smoothing hyperparameter.

This controls estimation variance without destroying structure.

#### 5.2.5 Optional transition-aware exit modeling
Define `next_distinct_state_H` = the first state observed after exit.

Estimate transition probabilities:
\[
\hat{P}_{i\to j} = \Pr(\text{next}=j \mid \text{exit},\ S=i)
\]
and model exit mean as a mixture:
\[
\mu_{\text{exit}}(t)=\sum_j \hat{P}_{i\to j}\ \mu_{\text{exit},j}(t)
\]
This lets the model distinguish “exit from heavy down into mild down” vs “exit into mild up” behavior.

---

### 5.3 Expert B: Price-action expert (rolling predictive model)
This expert models the “baseline” price dynamics conditional on recent path.

Baseline formulation:
\[
y_t = \beta^\top x_t + \varepsilon_t
\]
where \(x_t\) includes momentum and volatility features.

Model options (ordered by complexity):
- Ridge regression (robust, fast)
- ElasticNet (sparse)
- Gradient boosting with monotonic constraints (if desired)
- State-conditioned models (one per `hmm_state`) if strong heterogeneity exists

Recommended baseline:
- One Ridge model with standardized features.
- Optionally include `hmm_state` one-hot to allow state-dependent slopes.

---

### 5.4 Gate: learned mixture weight
Gate learns when liquidation dynamics dominate (high stress, one-sided pressure) vs when standard price dynamics dominate.

#### 5.4.1 Gate target construction (expert-competition label)
Within the training window, compute both experts’ predictions and define:
\[
z_t=\mathbf{1}\left(|y_t-\mu_{\text{liq}}(t)| < |y_t-\mu_{\text{px}}(t)|\right)
\]
Then learn:
\[
w_t=\Pr(z_t=1\mid g_t)
\]
where gate features \(g_t\) include:
- `logTotalP`, `dom`
- `age_in_state`
- `vol_1h`
- `hmm_state_conf`

**Important:** gate training should use **cross-fitting** (time-ordered folds) inside the training window to avoid in-sample bias.

#### 5.4.2 Final mixture output
\[
\mu_{\text{mix}}(t)=w_t\mu_{\text{liq}}(t)+(1-w_t)\mu_{\text{px}}(t)
\]

---

### 5.5 Uncertainty and heavy tails (distribution layer)
BTC returns are heavy-tailed and regime dependent (as your situation VaR/CVaR findings confirm).
Two complementary uncertainty outputs:

1) Parametric scale (from residual variance within window; used for sizing heuristics).
2) Conformal predictive intervals (distribution-free, robust to tails).

Conformal residual approach:
- Maintain rolling residuals: \(e_t=|y_t-\mu_{\text{mix}}(t)|\)
- Define \(q_{1-\alpha}\) = rolling quantile of \(e_t\)
- Predict interval:
  \[
  [\mu_{\text{mix}}(t)-q_{1-\alpha},\ \mu_{\text{mix}}(t)+q_{1-\alpha}]
  \]

---

## 6. Training Design (Online / Rolling / No‑Lookahead)

### 6.1 Horizon-aligned rolling window
At forecast time `T`:
- window start: `T - 365D`
- window end for training labels: `T - H*bar_size`
  because `y_t` and `exit_next_H(t)` require future values.

Define:
- `train_start = T - 365D`
- `train_end = T - H*10min`

Only use samples with `time ∈ [train_start, train_end]`.

### 6.2 Refit schedule
To reduce compute:
- Refit every `K` bars (suggest `K=144`, 1 day), but predict each bar.

### 6.3 Training steps per refit
At each refit time `T`:

1) Slice training window `[train_start, train_end]`.
2) Build feature matrices:
   - price-action features \(x_t\)
   - hazard features for exit modeling
   - group keys for situation/age_bucket
3) Fit Expert B (price model) on training samples with available target.
4) Fit hazard model(s) for `p_exit` on training samples.
5) Compute group statistics for `mu_stay`, `mu_exit` using shrinkage:
   - means and variances per group.
6) Fit gate model:
   - generate out-of-fold predictions for both experts
   - build label `z_t`
   - fit logistic classifier for weight `w_t`
7) Initialize/refresh conformal residual buffer (rolling).

### 6.4 Cross-fitting detail (recommended)
Because training uses overlapping time series, do time-ordered folds:
- split training window into sequential blocks
- for each fold, **purge/embargo the last `H` bars** before the validation block (avoid overlapping forward-return labels), then fit experts on earlier blocks and predict on the next block
- use these predictions to generate unbiased `z_t` labels for gate training

This prevents optimistic gate weights.

---

## 7. Inference / Application Procedure (Online)

At each time `t` (during run-time):

1) Compute features using only data ≤ `t`:
   - `hmm_state`, `situation`, `age_in_state`, `age_bucket`
   - price features
   - liquidation features (if present)
2) Compute `p_exit(t)` from hazard model.
3) Compute `mu_stay(t)` and `mu_exit(t)` from hierarchical stats (with shrinkage).
4) Compute `mu_liq(t)` using stay/exit mixture.
5) Compute `mu_px(t)` from price-action model.
6) Compute `w(t)` from gate model.
7) Output:
   - `mu_mix(t)`
   - optional uncertainty: conformal interval
8) Update residual buffer once `y_t` is observed (i.e., at `t+H`).

---

## 8. Evaluation Plan (Forecast + Risk + Trading)

### 8.1 Forecast accuracy metrics (online OOS)
Compute on out-of-sample predictions:

- **MAE:** \(\mathbb{E}|y-\hat{y}|\)
- **MSE / RMSE**
- **IC (Information Coefficient):** corr(\(\mu_{\text{mix}}\), \(y\))
- **Directional accuracy:** \(\Pr(\text{sign}(\mu_{\text{mix}})=\text{sign}(y))\)

Segmented evaluation (critical):
- by `hmm_state` (1..5)
- by `situation`
- by intensity buckets of `TotalP` (e.g., deciles)
- by `age_bucket` (entry vs late regime)

This reveals whether the model is truly capturing liquidation dynamics.

### 8.2 Duration/hazard model evaluation
Evaluate `p_exit` quality:
- Brier score
- AUC (exit vs no-exit)
- calibration plots
- hazard monotonicity with age in heavy states (diagnostic for your hypothesis)

### 8.3 Tail / risk evaluation (aligns with your situation distribution work)
Within situations and regimes compute:
- realized skewness
- empirical quantiles (1%, 5%, 95%, 99%)
- CVaR / expected shortfall
- confirm whether predicted intervals achieve desired coverage especially during heavy states

### 8.4 Overlapping target caution and statistical validity
Because `H=3` produces overlapping targets, naive t-stats are inflated.

Recommended:
- evaluate on **non-overlapping timestamps** (every 3 bars) for clean independence approximation
- or use **block bootstrap** / block permutation tests for IC and PnL significance
- or HAC-style adjustments (less direct in this context, but possible)

### 8.5 Trading-oriented evaluation (optional but recommended)
A minimal strategy to test economic value:

- trade every `H` bars (non-overlapping holds)
- position:
  - `pos = sign(mu_mix)` or
  - `pos = clip(mu_mix / (scale + eps), -cap, cap)` (risk-scaled)
- cost model:
  - fixed bps per turnover
  - optionally increase costs during high `TotalP` (liquidity worse in cascades)

Report:
- Sharpe (annualized), max drawdown
- tail risk of PnL (VaR/CVaR)
- performance by regime/situation
- turnover and cost sensitivity

---

## 9. Implementation Guidance (Python-Ready Structure)

### 9.1 Recommended module layout
- `data.py`: loading, cleaning, alignment
- `features.py`: compute returns, episodes, situation, liquidation and price features
- `models/price_expert.py`: rolling ridge/elastic model
- `models/hazard.py`: exit probability model(s)
- `models/liq_expert.py`: group stats + shrinkage + stay/exit mixture
- `models/gate.py`: learned gate with cross-fitting
- `uncertainty.py`: conformal intervals
- `backtest.py`: walk-forward runner + evaluation metrics + (optional) trading simulation
- `report.py`: diagnostic plots/tables

### 9.2 Minimal feature lists for first production version
Price expert:
- `[r_10m, mom_1h, mom_3h, mom_12h, vol_1h, vol_3h, vol_12h]`

Hazard/gate:
- `[age_in_state, vol_1h, logTotalP, dom, hmm_state_conf]` (if available)

Group keys:
- `situation`, `age_bucket`, `exit_next_H`

---

## 10. Future Development Suggestions (Research Roadmap)

### 10.1 Use soft state probabilities (strong recommended upgrade)
Replace hard `hmm_state` with posterior probabilities \(p_{t,i}\):
- hazard:
  \[
  p_{\text{exit}}(t)=\sum_i p_{t,i}\ p_{\text{exit}}(t\mid S=i)
  \]
- liquidation expert means:
  \[
  \mu_{\text{liq}}(t)=\sum_i p_{t,i}\ \mu_{\text{liq}}(t\mid S=i)
  \]
This smooths boundaries and reduces discontinuities.

### 10.2 Full HSMM refit (only if overlay is insufficient)
If the overlay shows large residual miscalibration, consider fitting a proper HSMM:
- state durations explicitly parameterized (e.g., Weibull / negative binomial / nonparametric)
- emissions jointly modeled (liquidation features + possibly returns)
- inference via forward algorithm with duration states
This is heavier but theoretically clean.

### 10.3 Add exogenous derivatives/microstructure features
To better represent the leverage reservoir and fragility:
- funding rate, OI changes, basis
- realized spread / order book depth / imbalance (if available)
- volume, trade imbalance, volatility-of-vol
- exchange-specific liquidation feeds (if richer granularity exists)

### 10.4 Hawkes/self-exciting modeling of liquidation bursts
Liquidations can cluster and self-excite (cascades). A Hawkes-style intensity model for liquidation events could feed the hazard and gate.

### 10.5 Regime‑conditional risk engine
Use your situation-specific VaR/CVaR estimates to build:
- position sizing rules
- dynamic stop/TP logic
- “avoid trading” filters in extreme tail-risk situations

### 10.6 Structural impact modeling
If you later add order book liquidity measures, consider integrating impact models:
- approximate impact scaling with volatility and depth
- map forced liquidation flow magnitude to expected impact

### 10.7 Causality-aware diagnostics
Given circular causality:
- test predictive stability under perturbations
- use placebo features / lag structure validation
- conduct forward-feature ablations and regime-specific residual analysis

---

## 11. Deliverables (Outputs and Artifacts)

Per bar, preserve:
- `time`, `price`, `hmm_state`

Append:
- `prev_distinct_state`, `situation`, `episode_id`, `age_in_state`, `age_bucket`
- liquidation features (`TotalP`, `NetP`, `RPN`, `dom`, `logTotalP`) if available
- price features (`mom_*`, `vol_*`, `r_10m`)
- hazard: `p_exit`
- predictions: `mu_liq`, `mu_px`, `w_liq`, `mu_mix`
- uncertainty: `lo_95`, `hi_95` (or other alpha)
- realized: `y_fwd` (for evaluation only, not used at time t)

---

## 12. Walk-Forward Algorithm (Pseudocode)

```text
for each refit time T:
    train_window = [T-365D, T-H]
    fit price_expert on train_window
    fit hazard_model(s) on train_window
    compute (situation, age_bucket, exit) stats with shrinkage
    cross-fit experts inside train_window to build gate labels
    fit gate_model on train_window
    reset/update conformal residual buffer

for each time t until next refit:
    compute features at t (past-only)
    p_exit = hazard_model(t)
    mu_stay = shrink_stats(situation, age_bucket, exit=0)
    mu_exit = shrink_stats(situation, age_bucket, exit=1)
    mu_liq = (1-p_exit)*mu_stay + p_exit*mu_exit
    mu_px = price_expert(t)
    w = gate_model(t)
    mu_mix = w*mu_liq + (1-w)*mu_px
    interval = conformal(mu_mix, past residuals)
    store outputs

Trade Mechanism
# Quantitative Trading Mechanism Design (BTC)  
**Liquidations → HMM Regimes → MOE Forecast → “Difference” Signal → Positioning Policy**

## Your Role
Act as a **senior quantitative researcher / systematic trader** specializing in **crypto derivatives microstructure**.  
Your job is to **turn my existing research pipeline into a concrete, tradable mechanism** (signal + position rules + risk + evaluation + implementation blueprint).  
Be rigorous, avoid look-ahead bias, and keep everything **production-oriented**.

---

## Asset & Trading Universe
- **Target asset:** BTC (assume BTC perpetual futures unless the files specify otherwise)
- **Decision frequency / horizon:** **30-minute bars** (signal generation and rebalancing on 30-min cadence)
- **Positioning convention (default):** long-only with `position ∈ [0, 1]` unless the files explicitly indicate shorting is required. If you include shorting, clearly state how the “super hot/cold” constraints map to `[-1, +1]`.

---

## Core Market Theory (Futures → Liquidations → Price → Sentiment Feedback Loop)
Use the following as the economic foundation:

1. In futures, gross long and short notional are matched at every moment; the asymmetry is **who is more levered / fragile / forced**.
2. **Liquidations are forced market orders**:
   - **Long liquidations** occur when price drops: forced selling → adds **downward** pressure.
   - **Short liquidations** occur when price rises: forced buying → adds **upward** pressure.
3. Liquidations can create a **positive feedback loop**:
   - liquidation → price move → triggers more liquidation → accelerates price move
4. After one-sided liquidation cascades, that side’s leverage gets “washed out,” often leading to **overshoot then mean reversion / repair**.

**Implication:** liquidation-driven regimes can be trend-accelerating during cascades, but also reversal-prone after exhaustion.

---

## Data Inputs & Liquidation Features
I work with futures liquidation data and derived features:

- `P_eff_L`: effective long liquidation (forced long close pressure)
- `P_eff_S`: effective short liquidation (forced short close pressure)

Derived:
- `NetP_eff  = P_eff_L - P_eff_S` (net directional liquidation pressure)
- `TotalP_eff = P_eff_L + P_eff_S` (overall liquidation intensity)
- `RPN = P_eff_L / (P_eff_L + P_eff_S)` (relative dominance of long-side forced pressure)

Assume these are available aligned to the 30-minute bar, unless the files state a different sampling scheme.

---

## Existing Regime Model: HMM (5 Hidden States)
I trained an HMM on liquidation features (5 states). Economically, I want states to correspond roughly to:

- **State 1:** high liquidation pressure that tends to push price **UP**
- **State 2:** neutral liquidation pressure; price mostly **NOT driven** by liquidation
- **State 3:** mild liquidation pressure that tends to push price **UP** (partial liquidation impact)
- **State 4:** high liquidation pressure that tends to push price **DOWN**
- **State 5:** mild liquidation pressure that tends to push price **DOWN** (partial liquidation impact)

**Important inconsistency:** later in my notes I mention “upward like hmm_state is 1,2” even though state 2 is defined as neutral.  
**You must resolve this inconsistency** using the attached files and/or empirical evidence from the CSV (e.g., conditional forward returns by state, conditional liquidation dominance, intensity, transition patterns). Do **not** guess.

---

## Existing Forecast Model: MOE (Mixture of Experts)
I trained an MOE model to **predict future 30-minute price change** using:
- `hmm_state`
- `duration` (time spent in the current state, or similar)

Model design details are in:
- `model_philosophy.md`

---

## “Difference” Signal (Expected vs Realized)
I compute the difference between:
- **expected** 30-min price change (from the MOE model), and
- **realized** 30-min price change

Then I apply additional processing (details in):
- `btc_difference_plan_and_design.md`

The output dataset:
- `period_records_light.csv`

In this CSV:
- `x` is the “difference” metric
- `kind ∈ {high, medium, low}`
  - **high**: realized price change is **higher** than expected (market outperforms liquidation-driven expectation → extra bullish force)
  - **low**: realized price change is **lower** than expected (extra bearish force)
  - **medium**: near expectation / ambiguous

**Critical constraint:** if `x` uses realized future returns, it is only known *after* the 30-minute window closes.  
Therefore, any tradable strategy must use a **lagged** version (e.g., trade at time *t* using `x_{t-1}` / `kind_{t-1}`), or otherwise explicitly define the timing to avoid look-ahead bias.

---

## 2) Data understanding (must do first)
I provide real data: `period_records_light.csv`. First:

1) **List the available columns** and infer/confirm definitions (timestamp granularity, price/return fields, liquidation features, hmm_state/duration, MOE outputs, x/kind, etc.).

2) Explain, using financial theory and microstructure reasoning, what liquidation pressure likely represents in my data:
- forced liquidation cascades and squeezes  
- reflexivity / feedback loops  
- market maker absorption / dealer hedging effects  
- divergence between mechanical liquidation push and discretionary flows

3) Identify whether `hmm_state` behaves like:
- Upward liquidation pressure / “hot” (often states 1–2)
- Neutral / transition / mixed (often state 3)
- Downward liquidation pressure / “cold” (often states 4–5)

…but **validate these interpretations from the data** (do not assume; compute conditional forward returns and liquidation imbalance by state).

4) If any key definitions are missing, state your assumptions and how they affect conclusions and strategy risk.

---

## 3) Route / Transition Feature Engineering (must implement conceptually)
I want you to analyze the changing route of `hmm_state`, not just the current label.

For each record t, define:
- `prev_diff_state(t)`: the most recent past `hmm_state` value that is different from the current `hmm_state(t)` (last regime change anchor).
- `situation(t) = [prev_diff_state(t), hmm_state(t)]` (transition-pair feature).

To support multi-step route rules (e.g., 5→4→3, 1→2→3), also define:
- `prev2_diff_state(t)`: the distinct state before `prev_diff_state(t)` (second anchor).
- `route_signature(t) = [prev2_diff_state(t), prev_diff_state(t), hmm_state(t)]`.

Also compute/characterize:
- Run length / time-in-state (how long current state has persisted).
- Transition frequency and stability (e.g., 1↔2 choppiness vs 4→5 persistence).
- A transition matrix and notable high-probability transitions.
- (Recommended for “early warning”) a one-step HMM transition probability, or a proxy for “state shift risk,” if available.

---

## 4) Regime × Kind Analysis (15 combinations)
There are 15 combinations from `hmm_state (5)` × `kind (3)`.

Interpret `kind` as “market performance vs expectation”:
- **high** = better than expected
- **medium** = near expected
- **low** = worse than expected  
(If the dataset defines kind differently, adapt and document the mapping.)

For each of the 15 combinations, and also for each major `situation=[prev,current]` transition and key `route_signature`, compute evidence such as:
- Count / frequency
- Average and distribution of forward returns (multiple horizons: 1, 3, 5, 10 bars — adjust to data frequency)
- Volatility / drawdowns following the regime
- Liquidation intensity / imbalance statistics (`TotalP_eff`, `NetP_eff`, `RPN`)
- “Early” vs “late” move behavior (edge immediately after transition vs after persistence)

---

## 10) Trading Belief / Intended Behavior (Use as Priors, Validate with Data)
Translate the following beliefs into a systematic, continuous mechanism, then validate/adjust using empirical evidence.

### 10.1 Core philosophy: liquidation is mechanical push; difference is hidden force
1) **Liquidation pressure is the baseline driver**, capturing forced flow mechanics.
2) **Difference (`x`, `kind`) is equally important**, capturing non-liquidation forces (spot demand/supply, absorption, whales, macro/event flows).
3) Focus on **position construction**: identify build zones vs sell zones, not perfect single-bar timing.
4) The mechanism should be **anticipatory**, not purely reactive, using transitions, duration, intensity, and difference.

---

### 10.2 Build-up rules (priors) — when to add BTC exposure
#### A) Build up if liquidation shows upward pressure AND BTC doesn’t perform worse than expectation
- **State transfer to 1 or 2 from 3/4/5**, and `kind != low` → **buy a part**.
- **State 3 is neutral and route-sensitive**:
  - If route is **5 → 4 → 3** or **5 → 3** → **buy some**.
  - If route is **4 → 3** → **buy a small part**.

#### B) Build up if BTC performs better than expectation while liquidation shows downward pressure (dangerous “probe buy”)
- In **state 4 or 5**, if `kind = high` → **buy a part carefully**.
- This is dangerous because liquidation still implies downward pressure. Therefore implement a systematic “probe + confirm/abort” behavior:
  - Enter smaller first.
  - If BTC performs worse after entry (e.g., next observed `kind` becomes `low` or `x` turns bearish), **sell back / reduce** promptly.
  - Must be implemented **without look-ahead** via lagged confirmation (e.g., using `kind_{t-1}` at decision time).

#### C) Build up if BTC performs better than expectation while liquidation is neutral
- In **state 3**, if `kind = high` → **buy a part**.

---

### 10.3 Sell / reduce rules (priors) — when to distribute / de-risk
#### D) Sell out if liquidation shows downward pressure AND BTC doesn’t perform better than expectation
- **State transfer to 4 or 5 from 1/2/3**, and `kind != high` → **sell a part**.
- **State 3 is neutral and route-sensitive**:
  - If route is **1 → 2 → 3** or **1 → 3** → **sell some**.
  - For **2 → 3** → **sell some**, but **less** than the “1 → … → 3” amount.

#### E) Sell out if BTC performs worse than expectation while liquidation shows upward pressure (dangerous “sell into strength”)
- In **state 1 or 2**, if `kind = low` → **sell a part carefully**.
- This is dangerous because liquidation still implies upward pressure. Therefore, implement systematic “sell + confirm/undo” behavior:
  - Sell first.
  - If BTC performs better after the sell (e.g., next observed `kind` becomes `high` or `x` turns bullish), **buy back / re-add**.
  - Must be implemented **without look-ahead** via lagged confirmation.

#### F) Sell out if BTC performs worse than expectation while liquidation is neutral
- In **state 3**, if `kind = low` → **sell a part**.

---

### 10.4 Position control bands (must be enforced)
These are explicit portfolio constraints (unless emergency risk controls override):

- **Super hot (keep position very high):**  
  super hot = (`state == 1` AND `kind != low`) OR (`state == 2` AND `kind == high`)  
  target: **position ≥ 90%**  

- **Super cold (keep position very low):**  
  super cold = (`state == 4` AND `kind != high`) OR (`state == 5` AND `kind == low`)  
  target: **position ≤ 10%**  

These bands must be implemented in a way that does not create churn (use smoothing, trade budgets, cooldowns).

---

### 10.5 Trade frequency, trade amount, and cost discipline (hard production constraints)
- **Trade frequency target:** **0–5 trades/day** (some days none; some days more).
- **Trade amount per execution:** typically **5% to 75%** each time (position fraction / notional), unless emergency risk exit triggers.
- **Transaction costs are critical:**  
  Backtests must include explicit **fees + slippage**, and the mechanism should minimize churn and trading cost.

---

## 5) Strategy design requirements (continuous + position-aware)
Design a trading mechanism that outputs at every time t:

- `target_position(t)` in a continuous range (e.g., 0–1 for long-only; or -1..+1 if shorting is allowed)
- `trade_delta(t) = target_position(t) - current_position(t)` with constraints:
  - max change per bar
  - minimum trade threshold (to avoid small costly rebalances)
  - optional cooldown rules (to control turnover)

The mechanism must use:
- current `hmm_state(t)`
- `situation(t) = [prev_diff_state(t), hmm_state(t)]`
- `route_signature(t)` where needed (multi-step routes like 5→4→3, 1→2→3)
- `kind(t)` and/or numeric `x(t)` (with correct lagging)
- time-in-state / persistence
- liquidation intensity (`TotalP_eff`) and dominance (`NetP_eff`, `RPN`) as optional filters
- current position and risk state (position-aware behavior)

Avoid hard thresholds where possible; use smooth mappings (piecewise-linear, logistic, score-to-position scaling).

---

## 7) Risk management (must be explicit)
Propose concrete controls:
- Max position limit, max leverage (if applicable), max trade per bar
- Volatility scaling (smaller size in high vol)
- Regime-change shock handling (fast flips in situation/route or short time-in-state)
- Stop-loss / trailing stop / time stop logic (define clearly; avoid overfit)
- Drawdown guardrails (reduce exposure after consecutive losses or abnormal liquidation spikes)
- Transaction cost + slippage modeling assumptions
- Funding (if trading perps): include it or clearly state it is excluded and why

---

# Your Task
Design a **complete trading mechanism** based on my current work.

---

## Step 1 — Read and Validate Inputs
Using the attached files, do the following:

1) Summarize `model_philosophy.md` (what MOE outputs, inputs, gating, any post-processing).  
2) Summarize `btc_difference_plan_and_design.md` (exact definition of `x`, how `kind` is assigned, smoothing/normalization).  
3) Inspect `period_records_light.csv`:
   - list all columns and their meaning (infer from names + docs)
   - identify timestamp index, bar alignment, and whether rows represent 30-min periods
4) Confirm exact definitions and signs:
   - Is `x = realized - expected` or `expected - realized`?
   - What unit is “price change” (log return, simple return, bps, dollars)?
5) Confirm tradability timing:
   - At what timestamp is the signal known?
   - Which fields must be lagged to avoid look-ahead?

---

## Step 2 — Define the Signal Logic (No Look-Ahead)
Create a signal that uses only information available at decision time.

At minimum, incorporate:
- `hmm_state`
- `duration` / run length
- `kind` (and/or numeric `x`)
- optionally `TotalP_eff` as “liquidation intensity filter”
- (recommended for “early warning”): HMM one-step transition probability or a proxy for “state shift risk,” if available
- route logic via `situation` and `route_signature` (multi-step transitions)

---

## Step 3 — Propose a Rule-Based Trading Policy
Produce a **clear, implementable policy** for BTC positioning:
- Actions: `Long`, `Reduce`, `Flat` (and optional position sizes like 0.10/0.25/0.50/0.90/1.00)
- A **decision table** mapping `(hmm_state, kind)` → action
- Explain how `duration` modifies behavior (persistence filter, regime-change caution, acceleration/exhaustion detection)

You must explicitly address:
- What to do in **State 2** (neutral vs supportive) and how `kind` influences decisions there
- What to do when liquidation regime direction conflicts with `kind`
- How to treat **high-intensity** (state 1/4) vs **mild** (state 3/5) regimes
- How you will implement “early warning” without look-ahead (transitions, rising intensity, persistent residuals)
- How to enforce trade frequency and trade amount constraints without excessive churn

---

## Step 4 — Risk Management & Execution Rules
Include production-grade controls:
- Position sizing method (fixed notional, volatility scaling, or confidence scaling using `|x|` / `TotalP_eff`)
- Max exposure / leverage caps
- Stop-loss / take-profit logic (if used, define clearly and avoid curve-fitting)
- Cooldown rules after flips or large moves
- Transaction cost and slippage assumptions for backtesting (must be explicit)
- Handling of funding (if trading perps): include or state excluded and why

---

## Step 5 — Backtest & Evaluation Plan
Provide a concrete plan to evaluate the mechanism:
- Train/validation split or walk-forward evaluation
- Metrics: CAGR/total return, Sharpe, Sortino, max drawdown, hit rate, profit factor, turnover, exposure, tail risk
- Regime-conditional performance (performance by HMM state, by `kind`, by `situation`, and by `route_signature`)
- Robustness checks:
  - sensitivity to thresholds (e.g., `kind` boundaries / `x` quantiles)
  - stability across time slices (bull/bear/high vol)
  - ablation tests (remove `duration`, remove `kind`, remove `TotalP_eff`, remove route features)
  - turnover/cost sensitivity (fees/slippage)

---

## Step 6 — Implementation Blueprint
Deliver:

1) **Signal specification** (math + logic), including exact lagging rules.  
2) **Pseudocode** for live signal generation (with correct lagging).  
3) **Python-style function skeleton**:
   - `generate_signals(df) -> df_signals`
   - `backtest_positions(df_signals, initial_equity=..., fee_model=..., slippage_model=...) -> (df_bt, performance_summary)`
4) Clear notes on what data must be available in real time vs only after bar close.

### Backtest output dataset requirement (must export per timestamp)
In addition to summary metrics, the backtest must output a per-timestamp “trade tape / equity curve” dataset including at minimum:
- `trade_amount(t)` (executed size each bar; in position fraction and/or USD notional — specify units)
- `position(t)` (post-trade position fraction)
- `portfolio_value(t)` (equity curve; specify mark-to-market convention)

Strongly preferred additional fields for debugging/production parity:
- `target_position(t)`, `trade_delta(t)`
- `fees(t)`, `slippage_cost(t)` (explicit cost model)
- `pnl(t)`, `bar_return(t)`
- `cash(t)` / `margin_used(t)` (if margin modeled)
- `funding_pnl(t)` (if included)

---

# Output Requirements (Strict)
As this mechanism is super complex.
You can design a trade mechanism.
Also consider building a model to find the best position at each time point.
Please provide me the trade design, also model recommendations.
Analyze each model you recommend, I will select from them





## Deliverables
Format your answer like this (and include all items):

- **Data interpretation & assumptions** (financial meaning of features, timing, bar alignment)
- **Assumptions & verified definitions** (sign conventions, units, tradability timing, lagging)
- **Regime characterization tables** (state → liquidation dominance/intensity/returns)
- **15 combos:** `hmm_state × kind` with forward-return/risk stats
- **Key transitions:** `situation=[prev,current]` and key `route_signature` patterns with early/late edge
- **Mechanism design**
  - continuous scoring model → `target_position(t)`
  - how position changes across regimes/transitions/routes
  - how trade budgeting/cooldowns enforce 0–5 trades/day
  - how trade sizes enforce 5%–75% per trade
- **Risk controls** (parameters + rationale)
- **Pseudo-code** (clear enough to implement)
- **Backtest plan** (no look-ahead; walk-forward/split; metrics like Sharpe, max DD, turnover, slippage sensitivity)
- **Implementation skeleton** (pseudocode + Python-like)
- **Backtest output schema** (must include `trade_amount`, `position`, `portfolio_value` per timestamp)

Constraints:
- Do not use future information (no look-ahead).
- Do not claim guaranteed profit.
- Provide evidence-based reasoning and identify failure modes.
- If any file content is missing, explicitly state what is missing and provide a fallback approach using only the information above.

---

## Your response must be structured as follows

1. **Assumptions & Verified Definitions**  
   - Confirm sign conventions, timing, and how to avoid look-ahead.

2. **Mechanism Overview (1–2 pages max)**  
   - High-level description: liquidation regime + “difference” overlay + route logic + cost-aware execution.

3. **Decision Table**  
   - A concise table: `(state, kind)` → `(direction, size, hold period, conditions)`  
   - Include special handling for state 3 and route signatures (e.g., 5→4→3, 1→2→3).

4. **Signal Computation Details**  
   - Exact formulas and lagging rules (including `kind/x` lag).  
   - How duration/run-length and intensity modify signals.  
   - How “probe + confirm/abort” is implemented without look-ahead.

5. **Risk & Execution Rules**  
   - Position sizing, max risk, exits, costs, cooldown/trade budget, slippage.

6. **Backtest Design & Diagnostics**  
   - Evaluation method + robustness checks + regime/transition analysis + cost sensitivity.  
   - Explicitly include per-timestamp outputs: `trade_amount`, `position`, `portfolio_value`.

7. **Implementation Skeleton (Pseudocode + Python-like)**  
   - Ready to translate into code.  
   - Must output the per-timestamp backtest dataset.

---

## Attached Files
- `model_philosophy.md`
- `btc_difference_plan_and_design.md`
- `period_records_light.csv`




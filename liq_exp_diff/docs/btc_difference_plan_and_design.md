# BTC forecast-error (difference) period detection

This document contains:

- Complete difference analysis plan (causal, heavy-tail Kalman, state-conditional)
- Parameter guide (tuning knobs and typical scales)
- Difference code design (project architecture and data flow)

---

## Complete difference analysis plan

### 1) Define “difference” in a strictly causal way

You forecast at **forecast time** \(t\) the next **30-minute** simple return:

\[
\mu_t = \texttt{mu\_mix}_t
\]

Because realized 30-minute return uses future price, the **forecast error becomes known at event time** \(t+30m\).  
To avoid any “future data” usage at a given timestamp, we **timestamp the error at event time**.

Let the grid be 10 minutes and \(h=3\) steps (30 minutes). At **event time index** \(t\):

- realized 30-minute return (fully known at event time \(t\)):

\[
r^{real}_{event}(t) = \frac{P_t}{P_{t-h}} - 1
\]

- expected return used (forecast made at time \(t-h\)):

\[
\mu_{used}(t) = \mu_{t-h}
\]

- difference / forecast error known at time \(t\):

\[
e(t) = r^{real}_{event}(t) - \mu_{used}(t)
\]

✅ After this alignment, **everything is “past-only” at event time**.

---

### 2) Robustly normalize the error (reduce heteroskedastic noise)

Compute a trailing robust scale using **MAD** (Median Absolute Deviation):

\[
\sigma_t \approx 1.4826 \cdot MAD_t
\]

Normalize:

\[
z_t = \frac{e_t}{\sigma_t}
\]

- MAD is robust for BTC’s heavy tails.
- Uses only trailing windows; no future prices.

---

### 3) Denoise into a latent “error regime” using heavy-tail Kalman (no clipping)

Instead of clipping \(z_t\), use a **Student-t measurement** local-level filter:

\[
x_t = x_{t-1} + w_t,\;\; w_t\sim N(0,q)
\]
\[
z_t = x_t + v_t,\;\; v_t \sim t_\nu(0,r)
\]

Robust update (downweights outliers automatically):

- innovation: \( \text{innov}_t = z_t - x_{t|t-1} \)
- \( S = P_{pred} + r \)
- \( s^2 = \text{innov}^2 / S \)
- weight: \( w_t = \frac{\nu+1}{\nu+s^2} \)
- effective measurement variance: \( r_{eff} = r / w_t \)

Large jumps → small \(w_t\) → big \(r_{eff}\) → Kalman update is naturally damped.

---

### 4) Add `hmm_state` via state-conditional thresholds

Use a regime label `state_used` for conditioning:

- `state_alignment="signal"` (default): `state_used(t) = hmm_state(t-h)`  
  *“In the regime I believed I was in when I forecasted, how extreme was the error?”*

- `state_alignment="event"`: `state_used(t) = hmm_state(t)`  
  *“In the regime the market was in when the error realized, how extreme was it?”*

Compute thresholds **within each state** (per state quantiles of the filtered \(x_t\)).

---

### 5) Detect periods using hysteresis + optional post-processing

#### Rolling (walk-forward) thresholds — recommended

At recalibration index \(i\), compute thresholds from a trailing window:

\[
[i-L,\; i) \quad (\text{exclude } i)
\]

Then apply them to:

\[
[i,\; i+R)
\]

This guarantees thresholds never use future data relative to the point they’re applied to.

#### Hysteresis automaton (period detection)

Per point \(t\), using thresholds for the current `state_used(t)`:

- Neutral → HIGH if \(x_t \ge enter\_hi[state]\)
- HIGH → Neutral if \(x_t \le exit\_hi[state]\)
- Neutral → LOW if \(x_t \le enter\_lo[state]\)
- LOW → Neutral if \(x_t \ge exit\_lo[state]\)

Post-processing (offline shaping):

- enforce **min duration** (`min_len_points`)
- **merge gaps** ≤ `merge_gap_points` (same kind)

Output: stable contiguous **high-difference** / **low-difference** intervals.

⚠️ If you trade a per-bar `kind(t)` signal, do **not** use offline post-processed labels without an explicit delay (they can retroactively change earlier labels). Use the online hysteresis state machine output, or accept an intentional labeling lag.

---

### 6) Summarize and rank detected periods

For each interval:

- start/end/duration
- `x_mean/x_max/x_min` (smoothed regime strength)
- `err_mean/err_max/err_min` (raw difference magnitude)
- `dominant_state` + `state_counts`
- `kalman_weight_mean/min` (how outlier-driven it was)
- score (default):
  - HIGH: `score = x_mean * sqrt(n_points)`
  - LOW : `score = -x_mean * sqrt(n_points)`

---

## Parameter guide

### A) Kalman smoothing (controls persistence vs reactivity)

#### `kalman_q` (state noise variance)
- Typical range: `1e-5` … `1e-1`
- ↓ smaller → smoother `x` → **longer** periods, fewer flips  
- ↑ larger → more reactive `x` → **shorter** periods, more flips

#### `kalman_r` (nominal measurement variance)
- Typical range: `0.2` … `5` (if `z` is ~unit scale)
- ↑ larger → trust observations less → smoother `x`  
- ↓ smaller → trust observations more → more reactive `x`

---

### B) Heavy-tail robustness (controls sensitivity to jumps)

#### `kalman_nu` (Student-t DOF, must be > 2)
- Typical range: `3` … `20`
- ↓ smaller → heavier tail → **more robust** (jumps downweighted more)  
- ↑ larger → closer to Gaussian → less robust

Rule of thumb:
- BTC jumpiness too dominant → decrease `nu`
- Filter too sluggish on genuine shifts → increase `nu`

---

### C) “Extreme” definition (controls frequency of flagged periods)

#### Threshold quantiles
Defaults:
- `enter_hi_q=0.995`, `exit_hi_q=0.99`
- `enter_lo_q=0.005`, `exit_lo_q=0.01`

More extreme (rarer periods):
- `0.999/0.995` and `0.001/0.005`

Less extreme (more periods):
- `0.99/0.98` and `0.01/0.02`

Per-state overrides (config: `state_quantile_overrides`):
- Dict keyed by `hmm_state` (string or int) and optional `default`.
- Each entry may override any of `enter_hi_q/exit_hi_q/enter_lo_q/exit_lo_q`; missing fields fall back to global defaults.
- Validated: quantiles must be in (0,1); `enter_hi_q >= exit_hi_q` and `enter_lo_q <= exit_lo_q` per state.

#### Hysteresis gap
If periods flicker/chatter → widen gap (enter more extreme than exit).

---

### D) Period shaping (turns points into robust contiguous intervals)

#### `min_len_points`
Example: `6` = 60 minutes (6×10m)
- ↑ larger → only sustained regimes survive  
- ↓ smaller → admits brief regimes

#### `merge_gap_points`
Example: `2` = 20 minutes
- ↑ larger → merges close-by intervals → longer periods  
- ↓ smaller → keeps separate periods

---

### E) Rolling threshold adaptation (stability vs adaptivity + compute)

#### `threshold_lookback_points` (window length L)
Example: `1440` = 10 days
- ↑ larger → thresholds stable, slower drift  
- ↓ smaller → thresholds adapt faster but can get noisy

#### `threshold_recalibration_points` (update stride R)
Example: `144` = 1 day
- ↑ larger → fewer recalculations (faster), less adaptive  
- ↓ smaller → more adaptive, more compute

#### `min_count_per_state`
Example: `200`
- ↑ larger → more global fallback (less state-specific)
- ↓ smaller → more state-specific but noisier thresholds per state

---

### F) State alignment (interpretation choice)

#### `state_alignment`
- `"signal"` (default): condition on forecast-time regime (`hmm_state[t-h]`)
- `"event"`: condition on event-time regime (`hmm_state[t]`)

---

## Difference code design

### Data flow
1. **Read CSV** (`time`, `price`, `mu_mix`, `hmm_state`)
2. Build **event-time**:
   - `ret_real = price[t]/price[t-h]-1`
   - `mu_used = mu_mix[t-h]`
   - `err = ret_real - mu_used`
3. Rolling MAD scale → `sigma`, normalized error `z=err/sigma`
4. **Student-t Kalman** on `z` → latent `x`, plus `kalman_weight`
5. **Rolling state-conditional** thresholds (past-only windows)
6. Hysteresis segmentation → **periods**
7. Summaries + artifacts

---

### Modules
- `btc_diff/io.py`  
  Read + validate, timestamp parsing, monotonic sort.

- `btc_diff/transforms.py`  
  Event-time error construction + rolling MAD scaling (past-only).

- `btc_diff/kalman.py`  
  Heavy-tail (Student-t) local-level filter, one-sided (no smoother).

- `btc_diff/thresholds.py`  
  Rolling threshold schedule:
  - recompute from `[i-L, i)` only
  - apply to `[i, i+R)`  
  Exports `threshold_schedule.csv.gz` for auditability.
  Quantile levels can be per-state via `state_quantile_overrides`, resolved before schedule generation.

- `btc_diff/segments.py`  
  Hysteresis periods + min duration + gap merge, period summaries.

- `btc_diff/pipeline.py`  
  Orchestration and artifact writing.

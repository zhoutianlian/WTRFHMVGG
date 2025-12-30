# FHMV Model — System Description (Markdown)

> This is a production‑grade description of your **Factor‑based Hidden Markov Variant (FHMV)** with **Student’s‑t Mixture (StMM) emissions**, as implemented in `fhmv_core_engine.py` and aligned with your modeling doctrine (robust heavy‑tail emissions, log‑space numerics, observable training). 

---

## Table of Contents

* [0) Executive Snapshot](#0-executive-snapshot)
* [1) Generative Story & Parameterization](#1-generative-story--parameterization)

  * [1.1 Latent State Construction (Factorial → Combined)](#11-latent-state-construction-factorial--combined)
  * [1.2 Emissions: Student’s‑t Mixtures with State‑wise Scaling](#12-emissions-students-t-mixtures-with-state-wise-scaling)
* [2) Inference & Training (EM/ECM in Log‑Space)](#2-inference--training-emecm-in-log-space)

  * [2.1 E‑Step (Core)](#21-e-step-core)
  * [2.2 M‑Step (ECM): Emissions → Magnitude Parameters](#22-m-step-ecm-emissions--magnitude-parameters)
* [3) Numerical‑Stability Design](#3-numerical-stability-design)
* [4) Initialization, Monitoring, and Stopping](#4-initialization-monitoring-and-stopping)
* [5) Inference & User‑Facing Outputs](#5-inference--user-facing-outputs)
* [6) Configuration Surface & Shapes](#6-configuration-surface--shapes)
* [7) Practical Limits & Recommended Extensions](#7-practical-limits--recommended-extensions)
* [8) Minimal Mathematics](#8-minimal-mathematics)
* [9) Artifacts You Ship](#9-artifacts-you-ship)
* [10) Attribution](#10-attribution)

---

## 0) Executive Snapshot

* **Class/Engine:** `FHMVCoreEngine` — a factorial HMM variant whose **combined state** is the Cartesian product of **Persistence × Jump × Leverage** components.
* **Emissions:** **Student’s‑t mixture** per combined state with **state‑dependent scale** (multiplicative factors from the three components times a global variance scale).
* **Training:** **EM with ECM**—E‑step in log‑space; M‑step split into (i) StMM parameter updates and (ii) FHMV magnitude‑parameter updates.
* **Outputs:** **Smoothed/filtered state probabilities**, optional **Viterbi** path, and an optional **combined→final‑regime** mapping for interpretability.
* **Philosophy:** Heavy‑tailed robustness, log‑space numerics, and continuous observability of convergence/health. 

---

## 1) Generative Story & Parameterization

### 1.1 Latent State Construction (Factorial → Combined)

* **Factorial layout (config):**

  * `num_persistence_chains` (binary each, e.g., OFF/ON),
  * `num_jump_states`,
  * `num_leverage_states`.
* **Combined state count:**
  [
  N ;=; 2^{\text{num_persistence_chains}}
  \times \text{num_jump_states}
  \times \text{num_leverage_states}.
  ]
* **Optional regime mapping:** `combined_to_final_regime_mapping` collapses the (N) combined states into a smaller number of **final regimes** for downstream use (validated in the constructor).

### 1.2 Emissions: Student’s‑t Mixtures with State‑wise Scaling

* For each combined state (j), you fit a **K‑component Student’s‑t mixture**:
  [
  \big{\text{weight}*{jk},,\mu*{jk},,\Sigma^{\text{BASE}}*{jk},,\nu*{jk}\big}_{k=1}^{K}, \quad y_t\in\mathbb{R}^D.
  ]
* The **effective covariance** used in likelihoods is **scaled** by state‑specific factors:
  [
  \Sigma^{\text{EFF}}*{jk} = s_j \cdot \Sigma^{\text{BASE}}*{jk}, \qquad
  s_j = \sigma^2_{\text{overall}} \cdot C_j \cdot M_j \cdot L_j,
  ]
  where (C_j, M_j, L_j) come from the **Persistence/Jump/Leverage** membership of state (j).
* **Implementation notes:** (\log s_j) is computed and **clamped** before exponentiation to avoid overflow/underflow; (\Sigma^{\text{EFF}}_{jk}) is **PD‑stabilized** (diagonal/eigenvalue floor). Student’s‑t log‑pdf is evaluated via **Cholesky** with a **pinv** fallback.

> **Why Student’s‑t?** Financial/crypto features are **fat‑tailed** and shock‑prone. Heavy‑tailed emissions + multiplicative scale factors deliver **tail robustness** and **state‑conditioned heteroskedasticity**, in line with your doctrine. 

---

## 2) Inference & Training (EM/ECM in Log‑Space)

The `train()` loop maximizes data likelihood via EM. The **E‑step** runs forward recursions (and smoothing when requested) **entirely in log‑space**. The **M‑step** is split (ECM): first update the **StMM emission** parameters, then update the **FHMV magnitude** parameters.

### 2.1 E‑Step (Core)

1. **Emission log‑likelihoods** per time (t) and state (j):
   [
   \log b_{jt} ;=; \operatorname{logsumexp}*{k=1..K}
   \left[\log \text{weight}*{jk}

   * \log \text{St}*\nu!\big(y_t;\mu*{jk},\Sigma^{\text{EFF}}_{jk}\big)\right].
     ]
     (Tiny weights are skipped; mixture aggregation uses log‑sum‑exp.)
2. **Forward recursion** with **time‑varying (A_{t-1})** (transitions may depend on features):
   [
   \log \alpha_t(j) \leftarrow
   \operatorname{logsumexp}*i\big(\log \alpha*{t-1}(i)+\log A_{t-1}(i!\to!j)\big)

   * \log b_{jt}.
     ]
     Filtered posteriors are computed in the log domain; total log‑likelihood is (\operatorname{logsumexp}(\log\alpha_T)).

> When you call `get_state_probabilities(smoothed=True)`, the engine returns **smoothed** posteriors; `smoothed=False` returns **filtered** posteriors.

### 2.2 M‑Step (ECM): Emissions → Magnitude Parameters

* **ECM‑1 (StMM):** Update **mixture weights, means, base covariances, degrees of freedom** using responsibilities (\tau_{tjk}) and the Student’s‑t latent‑scale expectations (E[w],E[\log w]). Weights are re‑normalized, covariances regularized, and (\nu) nudged away from bounds ([\text{dof_min},\text{dof_max}]).
* **ECM‑2 (FHMV magnitude):** Update ({\sigma^2_{\text{overall}},,c1_{\text{persistence}},,\theta_c,,m1_{\text{jump}},,l1_{\text{leverage}}}). These govern (C_j, M_j, L_j) and thus the **scale** of (\Sigma^{\text{EFF}}_{jk}).

---

## 3) Numerical‑Stability Design

* **Log‑domain everywhere** for forward recursion, mixture aggregation, and log‑likelihood; use **log‑sum‑exp** with a max‑shift.
* **PD enforcement** on covariances: diagonal jitter/eigenvalue floors; **Cholesky → pinv** fallback path.
* **Scale clamping:** clip (\log s_j) to a safe range before exponentiation.
* **Boundary discipline:** clip (\nu), re‑normalize weights with safeties, guard against NaN/Inf.

> These rules implement the “numerical iron laws” from your doctrine: **abandon exactness, embrace stable approximations; log‑space or bust; always observable**. 

---

## 4) Initialization, Monitoring, and Stopping

* **Initialization:**

  * **Means:** KMeans on features,
  * **Base covariances:** diag of global feature variances,
  * **Mixture weights:** uniform,
  * **DoF:** safe clipped start,
  * **Initial state probs:** uniform.
* **Training telemetry:**
  The engine records **log‑likelihood history**, **parameter history**, **start/end timestamps**, **convergence flag**, and **total training time**.
  A `training_monitor.update(...)` callback emits **iteration**, **LL**, **iteration time**, and **parameter snapshots**.
* **Stopping:** (|\Delta \text{LL}| < \text{em_tolerance}); warn on LL drawdown; stop on NaN/Inf.

---

## 5) Inference & User‑Facing Outputs

* **Posterior probabilities:**
  `get_state_probabilities(smoothed=True|False)` → (T\times N) table (or collapsed to (T\times \text{num_fhmv_regimes}) if a mapping is provided).
* **Most‑likely path (Viterbi):**
  `get_most_likely_state_sequence(...)` runs a **log‑domain Viterbi** with **feature‑dependent transitions**, backtracks, and optionally maps the path to **final regimes**.

> **Usage note:** For decisioning, prefer the **smoothed posteriors (\gamma_t)**; treat Viterbi as a convenience, not ground truth. 

---

## 6) Configuration Surface & Shapes

**Structure & sizes**

* `num_persistence_chains`, `num_jump_states`, `num_leverage_states`,
* `num_stmm_mix_components` (= (K)), `num_features` (= (D)),
* Optional `num_fhmv_regimes` + `combined_to_final_regime_mapping`.

**Training controls**

* `em_max_iterations`, `em_tolerance`, `dof_min`, `dof_max`.

**Data & internal shapes**

* Input features: (T\times D) (DataFrame),
* Emission log‑likelihoods: (T\times N),
* Posteriors: (T\times N) (or (T\times) num_fhmv_regimes if collapsed).

---

## 7) Practical Limits & Recommended Extensions

* **State explosion.** Complexity scales with the **combined state count** (N). Keep (N) modest (e.g., few persistence chains; 2–3 states for jump/leverage) unless out‑of‑sample gains justify expansion. 
* **Hot‑loop acceleration.** JIT the **emission evaluation** and **forward recursion** (Numba/Cython) to eliminate Python‑loop overheads. 
* **SVI windowing (optional).** For long (T) or panel data, add **stochastic VI** with subsequence windows, boundary‑message caching, and natural‑gradient updates. 

---

## 8) Minimal Mathematics

**Emission (per combined state (j))**
[
p(y_t\mid j) ;=; \sum_{k=1}^{K}
\text{weight}*{jk};
\text{St}*{\nu_{jk}}!\big(y_t;\mu_{jk},,\Sigma^{\text{EFF}}*{jk}\big),\qquad
\Sigma^{\text{EFF}}*{jk} = s_j,\Sigma^{\text{BASE}}_{jk},; s_j=\sigma^2 C_jM_jL_j.
]

**Forward recursion (log‑domain)**
[
\log \alpha_t(j)=\operatorname{logsumexp}*i
\big(\log \alpha*{t-1}(i)+\log A_{t-1}(i!\to!j)\big)+\log b_{jt},\quad
\log\mathcal{L}=\operatorname{logsumexp}_j \log \alpha_T(j).
]

**ECM StMM updates**
Update ({\text{weight},\mu,\Sigma^{\text{BASE}},\nu}) from responsibilities (\tau_{tjk}) and Student’s‑t latent‑scale expectations; regularize (\Sigma), nudge (\nu) off bounds.

---

## 9) Artifacts You Ship

* **Parameters**

  * Emissions per state/component: ({\text{weight},\mu,\Sigma^{\text{BASE}},\nu}),
  * Magnitude: ({\sigma^2_{\text{overall}},c1_{\text{persistence}},\theta_c,m1_{\text{jump}},l1_{\text{leverage}}}),
  * `initial_state_probs_`, optional `combined_to_final_regime_mapping`.
* **Run metadata**

  * **log‑likelihood history**, **parameter history**, **convergence flag**, **timing**.

---

## 10) Attribution

This description reflects your code in `fhmv_core_engine.py` and aligns with your **FHMV + Approximate Inference Skill Pack** (heavy‑tailed emissions, log‑space numerics, observability, and scaling guidance). 

---

*If you’d like this as a downloadable `README.md` with a parameter glossary table, say the word and I’ll generate it exactly to your house style.*

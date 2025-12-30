from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import List, Optional, Dict, Any


def _filter_dataclass_kwargs(cls, d: Dict[str, Any]) -> Dict[str, Any]:
    """Drop unknown keys for backwards/forwards compatible config loading."""
    if not isinstance(d, dict):
        return {}
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in allowed}


@dataclass
class FeatureConfig:
    # Base frequency of the CSV (minutes). If None, inferred from timestamps.
    bar_minutes: Optional[int] = None

    # Decision cadence in minutes (trading cadence). Must be a multiple of bar_minutes.
    decision_minutes: int = 10

    # Forecast horizon (minutes). For your design, typically equals decision_minutes.
    horizon_minutes: int = 30

    # --- Feature toggles (what to compute/emit) ---
    # Price
    enable_price_logp: bool = True
    enable_price_r_bar: bool = True
    enable_price_momentum: bool = True
    enable_price_realized_vol: bool = True
    enable_price_T: bool = True

    # Liquidation core
    enable_liq_logTotalP: bool = True
    enable_liq_sdom: bool = True
    enable_liq_dom: bool = True
    enable_liq_rpn: bool = True
    enable_liq_zscores: bool = True
    enable_liq_deltas: bool = True

    # HMM / state features
    enable_hmm_probs: bool = True
    enable_hmm_entropy: bool = True
    enable_hmm_conf: bool = True
    enable_hmm_duration: bool = True

    # Difference features
    enable_difference: bool = True
    enable_difference_kind_enc: bool = True
    enable_difference_x_transforms: bool = True

    # Rolling windows for price features (minutes)
    mom_windows_min: List[int] = field(default_factory=lambda: [60, 180, 720])  # 1h, 3h, 12h
    vol_windows_min: List[int] = field(default_factory=lambda: [60, 180, 720])  # 1h, 3h, 12h

    # Robust z-score window for liquidation transforms (minutes)
    liq_z_window_min: int = 720  # 12h

    # --- Additional liquidation features (optional, computed if input columns exist) ---
    enable_liq_spike_kama: bool = True
    # Spike window (minutes) used for KAMA-based spike features (e.g. 24h on hourly data).
    liq_spike_window_min: int = 24 * 60
    liq_kama_fast_ema: int = 2
    liq_kama_slow_ema: int = 30

    enable_liq_roc: bool = True
    # Smoothing window (minutes) used before computing ROC/ROC2 (e.g. 13h on hourly data).
    liq_roc_smooth_window_min: int = 13 * 60

    # Difference recomputation settings (if mu_mix is present)
    recompute_difference_if_possible: bool = True
    diff_mad_lookback_min: int = 10 * 24 * 60  # 10 days
    # Student-t Kalman params (see btc_difference_plan_and_design.md)
    kalman_q: float = 1e-3
    kalman_r: float = 1.0
    kalman_nu: float = 5.0

    # --- Additional price features ---
    enable_price_kalman_slope: bool = True
    price_kalman_process_noise: float = 0.01
    price_kalman_measurement_noise: float = 1.0

    enable_price_vol_adaptive: bool = True
    price_vol_adaptive_short_window_min: int = 6 * 60
    price_vol_adaptive_long_window_min: int = 24 * 60
    price_vol_adaptive_min_weight: float = 0.3

@dataclass
class FHMVConfig:
    # Engine implementation:
    # - "slow": original full-cov engine (can be very slow for large T)
    # - "fast": vectorized/diag-cov engine (much faster, slight approximation)
    engine: str = "slow"  # "slow" | "fast"

    # Keep state count modest for stability + speed
    num_persistence_chains: int = 1
    num_jump_states: int = 2
    num_leverage_states: int = 2
    num_stmm_mix_components: int = 1

    em_max_iterations: int = 20
    em_tolerance: float = 1e-4

    # These bounds influence how sticky the latent process can become.
    # If you want longer durations, keep transition params near the stay-favored side.
    min_prob_transition_param: float = 0.01
    max_prob_transition_param: float = 0.99

    # Leverage-transition conditioning uses feature 'T'. We will provide T as a trend proxy.
    leverage_trend_threshold_pos: float = 0.1
    leverage_trend_threshold_neg: float = -0.1
    leverage_prob_stay_favored: float = 0.95
    leverage_prob_stay_unfavored: float = 0.80

    # Optional: how many final regimes you want after collapsing combined states.
    num_final_regimes: int = 6

    # --- Fast-engine knobs (only used when engine="fast") ---
    # See fhmv_refine/vendor/fhmv_core_engine_fast.py for details.
    fast_mode: bool = True
    covariance_type: str = "diag"  # "diag" (default fast) or "full" (falls back to slow math)
    cov_diag_floor: float = 1e-10
    magnitude_update_every: int = 1
    emission_block_size: Optional[int] = None

@dataclass
class MarketStatusConfig:
    # Continuous score smoothing half-life in minutes (12h default)
    score_smoothing_halflife_min: int = 12 * 60

    # Scale applied to the raw (Eret / Risk) score before smoothing.
    # This is a numeric convenience so thresholds/kappa can live in a human-sized range.
    score_scale: float = 100.0

    # Discrete status hysteresis thresholds (on score)
    enter_bull: float = 0.25
    exit_bull: float = 0.10
    enter_bear: float = -0.25
    exit_bear: float = -0.10

    # Hard risk-off trigger: if risk metric exceeds this quantile threshold
    # (computed on training), force status to RISK_OFF immediately.
    risk_off_quantile: float = 0.95

    # If using the FHMV6 regime set and AMB is present, optionally force pos=0 when
    # the posterior probability of AMB is high (AMB is treated as a no-trade zone).
    amb_prob_risk_off: float = 0.60

    # Minimum duration for discrete market status (minutes). Requirement: >= 12h
    min_status_duration_min: int = 12 * 60

    # Confidence penalty: low confidence scales down the position
    min_conf_for_full_risk: float = 0.6

    # Position mapping
    kappa: float = 2.0  # logistic steepness
    max_pos: float = 1.0
    min_pos: float = 0.0

@dataclass
class TrainingConfig:
    # Retrain schedule
    retrain_every_days: int = 30
    # Set to 0 to use all history before the as-of timestamp.
    train_lookback_days: int = 365

    # Warm start: reuse last month's parameters as init, then run fewer EM iterations.
    warm_start: bool = True
    warm_start_em_iters: int = 10

    # Purge last horizon to avoid overlapping label contamination in mapping (forward returns)
    embargo_steps: int = 3  # for 10m bars and 30m horizon; will be overridden based on bar_minutes

@dataclass
class BacktestConfig:
    # Transaction cost model (bps)
    fee_bps: float = 2.0
    slippage_bps: float = 2.0

    # Evaluate on non-overlapping decision points
    non_overlapping: bool = True

@dataclass
class PipelineConfig:
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    fhmv: FHMVConfig = field(default_factory=FHMVConfig)
    status: MarketStatusConfig = field(default_factory=MarketStatusConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    # Feature columns used by FHMV (set by the feature builder if None)
    feature_cols: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

def pipeline_config_from_dict(d: Dict[str, Any]) -> PipelineConfig:
    """Reconstruct PipelineConfig from a nested dict (artifact-safe)."""
    return PipelineConfig(
        feature=FeatureConfig(**_filter_dataclass_kwargs(FeatureConfig, d.get("feature", {}) or {})),
        fhmv=FHMVConfig(**_filter_dataclass_kwargs(FHMVConfig, d.get("fhmv", {}) or {})),
        status=MarketStatusConfig(**_filter_dataclass_kwargs(MarketStatusConfig, d.get("status", {}) or {})),
        training=TrainingConfig(**_filter_dataclass_kwargs(TrainingConfig, d.get("training", {}) or {})),
        backtest=BacktestConfig(**_filter_dataclass_kwargs(BacktestConfig, d.get("backtest", {}) or {})),
        feature_cols=d.get("feature_cols", None),
    )

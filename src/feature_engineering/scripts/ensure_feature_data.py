#!/usr/bin/env python3
"""
Ensure feature tables have all required columns and populated data.

Steps:
- Ensure schemas for all feature tables include expected columns (ALTER TABLE IF NOT EXISTS)
- Run a full backfill of features over all historical processed data
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List

repo_root = Path(__file__).resolve().parents[3]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.data_management.config_manager import ConfigManager
from src.data_management.database_manager import DatabaseManager
from src.feature_engineering.pipeline.feature_pipeline import FeatureEngineeringPipeline


REQUIRED_SCHEMAS: Dict[str, Dict[str, str]] = {
    'btc_features_rpn': {
        'price': 'NUMERIC',
        'risk_priority_number': 'NUMERIC',
        'lld_cwt_kf': 'NUMERIC',
        'fll_cwt_kf': 'NUMERIC',
        'fsl_cwt_kf': 'NUMERIC',
        'diff_ls_cwt_kf': 'NUMERIC',
        'lld_cwt_kf_smooth': 'NUMERIC',
        'diff_ls_smooth': 'NUMERIC',
        'corr_case': 'VARCHAR(10)',
        'delta_fll': 'NUMERIC',
        'delta_fsl': 'NUMERIC',
        'is_rpn_extreme': 'INTEGER'
    },
    'btc_features_bin': {
        'bin_index': 'INTEGER',
        'bin_momentum': 'NUMERIC',
        'bin_turn': 'INTEGER',
        'bin_mm_direction': 'INTEGER'
    },
    'btc_features_dominance': {
        'dominance': 'INTEGER',
        'dominance_last': 'INTEGER',
        'dominance_duration': 'INTEGER',
        'dominance_duration_total': 'INTEGER',
        'dominance_time': 'INTEGER',
        'dominance_class': 'VARCHAR(20)',
        'is_keep': 'INTEGER',
        'is_strengthen': 'INTEGER'
    },
    'btc_features_signals': {
        'hit_ceiling_bottom': 'INTEGER',
        'reverse_ceiling_bottom': 'INTEGER',
        'signal_l1': 'INTEGER',
        'signal_l2': 'INTEGER',
        'signal_l3': 'INTEGER',
        'signal_class': 'VARCHAR(50)'
    },
    'btc_features_advanced': {
        # KAMA
        'fll_kama': 'NUMERIC',
        'fsl_kama': 'NUMERIC',
        'price_kama': 'NUMERIC',
        # Spike ratio
        'fll_spike_kama': 'NUMERIC',
        'fll_spike_kama_ma': 'NUMERIC',
        'fll_spike_kama_strength': 'NUMERIC',
        'fll_spike_kama_direction': 'INTEGER',
        'fll_spike_kama_rolling_mean': 'NUMERIC',
        'fll_spike_kama_rolling_std': 'NUMERIC',
        'fll_spike_kama_zscore': 'NUMERIC',
        'fll_spike_kama_extreme': 'INTEGER',
        'fsl_spike_kama': 'NUMERIC',
        'fsl_spike_kama_ma': 'NUMERIC',
        'fsl_spike_kama_strength': 'NUMERIC',
        'fsl_spike_kama_direction': 'INTEGER',
        'fsl_spike_kama_rolling_mean': 'NUMERIC',
        'fsl_spike_kama_rolling_std': 'NUMERIC',
        'fsl_spike_kama_zscore': 'NUMERIC',
        'fsl_spike_kama_extreme': 'INTEGER',
        'price_spike_ema': 'NUMERIC',
        'price_spike_ema_ma': 'NUMERIC',
        'price_spike_ema_strength': 'NUMERIC',
        'price_spike_ema_direction': 'INTEGER',
        'price_spike_ema_rolling_mean': 'NUMERIC',
        'price_spike_ema_rolling_std': 'NUMERIC',
        'price_spike_ema_zscore': 'NUMERIC',
        'price_spike_ema_extreme': 'INTEGER',
        # ROC dynamics
        'fll_velocity': 'NUMERIC',
        'fll_acceleration': 'NUMERIC',
        'price_velocity': 'NUMERIC',
        'price_acceleration': 'NUMERIC',
        # Momentum
        'price_rsi': 'NUMERIC',
        'price_stoch_k': 'NUMERIC',
        'price_stoch_d': 'NUMERIC',
        # MACD
        'price_macd': 'NUMERIC',
        'price_macd_signal': 'NUMERIC',
        'price_macd_histogram': 'NUMERIC',
        # Kalman slope
        'kalman_slope': 'NUMERIC',
        'kalman_slope_filtered_price': 'NUMERIC',
        'kalman_slope_innovation': 'NUMERIC',
        'kalman_slope_smooth': 'NUMERIC',
        'kalman_slope_direction': 'INTEGER',
        'kalman_slope_acceleration': 'NUMERIC',
        'kalman_slope_volatility': 'NUMERIC',
        # Statistical moments
        'price_skewness': 'NUMERIC',
        'price_skew_signal': 'INTEGER',
        'price_kurtosis': 'NUMERIC',
        'price_excess_kurtosis': 'NUMERIC',
        'price_fat_tails': 'INTEGER',
        'price_jarque_bera': 'NUMERIC',
        'price_non_normal': 'INTEGER',
        'price_cv': 'NUMERIC',
        # Volatility
        'vol_adaptive': 'NUMERIC',
        'vol_garch': 'NUMERIC'
    },
}


def ensure_schema(db: DatabaseManager):
    with db.get_cursor() as cur:
        for table, cols in REQUIRED_SCHEMAS.items():
            for col, typ in cols.items():
                cur.execute(f"ALTER TABLE IF EXISTS {table} ADD COLUMN IF NOT EXISTS {col} {typ}")


def backfill_all_features(db: DatabaseManager, cm: ConfigManager) -> Dict[str, int]:
    # Determine full window from processed data
    rng = db.read_data("SELECT MIN(time) AS min_t, MAX(time) AS max_t FROM btc_processed_data")
    if rng.empty or rng['min_t'].iloc[0] is None:
        return {}
    start_time = rng['min_t'].iloc[0]
    end_time = rng['max_t'].iloc[0]

    # Use standard pipeline path for full backfill
    from src.feature_engineering.pipeline import feature_pipeline as fp_mod
    try:
        fp_mod.ENHANCED_UTILS_AVAILABLE = False  # force standard path
    except Exception:
        pass

    pipeline = FeatureEngineeringPipeline(db, None, cm)
    results = pipeline.run_feature_engineering(start_time=start_time, end_time=end_time, batch_size=10000)
    return results


def main() -> int:
    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())
    # Make sure tables exist
    db.create_tables()
    # Ensure schemas
    ensure_schema(db)
    # Backfill
    results = backfill_all_features(db, cm)
    print({k: int(v) for k, v in results.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

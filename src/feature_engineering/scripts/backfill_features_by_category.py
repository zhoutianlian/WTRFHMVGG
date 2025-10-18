#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
from typing import List, Dict


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.data_management.config_manager import ConfigManager
    from src.data_management.database_manager import DatabaseManager
    from src.feature_engineering.pipeline.registry import get_registry
    from src.feature_engineering.pipeline.feature_pipeline import FeatureEngineeringPipeline

    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())

    # Full window
    rng = db.read_data("SELECT MIN(time) AS min_t, MAX(time) AS max_t FROM btc_processed_data")
    if rng.empty or rng['min_t'].iloc[0] is None:
        print('No processed data')
        return 2
    start_time = rng['min_t'].iloc[0]
    end_time = rng['max_t'].iloc[0]

    pipeline = FeatureEngineeringPipeline(db, None, cm)
    registry = get_registry()

    categories: Dict[str, List[str]] = {
        'rpn': ['cwt_detrending', 'kalman_filtering', 'ema_smoothing', 'rpn_extreme', 'correlation_analysis', 'rpn_calculation'],
        'binning': ['kmeans_binning', 'bin_momentum', 'bin_analysis'],
        'dominance': ['dominance_calculation', 'dominance_status', 'dominance_classification', 'market_regime'],
        'signals': ['beta_calculation', 'ceiling_bottom', 'reversal_signal', 'signal_generation', 'signal_analysis'],
        'advanced': ['adaptive_volatility', 'kama_fll', 'kama_fsl', 'kama_price', 'spike_ratio_fll', 'spike_ratio_fsl',
                     'spike_ratio_price', 'roc_dynamics_fll', 'roc_dynamics_price', 'momentum_indicators',
                     'macd_price', 'kalman_slope', 'statistical_moments', 'garch_volatility']
    }
    table_names = {
        'rpn': 'btc_features_rpn',
        'binning': 'btc_features_bin',
        'dominance': 'btc_features_dominance',
        'signals': 'btc_features_signals',
        'advanced': 'btc_features_advanced'
    }

    base_df = db.get_data_range('btc_processed_data', start_time, end_time)
    if base_df.empty:
        print('No processed data in window')
        return 2

    # Process sequentially by category to satisfy dependencies within the same pass
    working = base_df.copy()
    def fix_sequence(table_name: str, id_col: str = 'id'):
        try:
            with db.get_cursor() as cur:
                cur.execute(
                    f"SELECT setval(pg_get_serial_sequence('{table_name}','{id_col}'), COALESCE(MAX({id_col}),1)) FROM {table_name}"
                )
        except Exception as e:
            print(f"Could not fix sequence for {table_name}: {e}")

    def store_category(df_in, table_name: str):
        # Keep only columns that exist in the target table
        cols_info = db.read_data(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema='public' AND table_name=%s
            """,
            (table_name,)
        )
        allowed = set(cols_info['column_name'].tolist()) if not cols_info.empty else set()
        keep = ['time'] + [c for c in df_in.columns if c in allowed and c not in ('time', 'id')]
        if len(keep) <= 1:
            return 0
        out = df_in[keep].copy()
        # Fill common categorical defaults
        if 'dominance_class' in out.columns:
            out['dominance_class'] = out['dominance_class'].fillna('Congestion')
        if 'signal_class' in out.columns:
            out['signal_class'] = out['signal_class'].fillna('Neutral')
        out = out.fillna(0)
        try:
            db.insert_dataframe(out, table_name, conflict_resolution='update')
        except Exception as e:
            if 'pkey' in str(e).lower() or 'duplicate key value violates unique constraint' in str(e).lower():
                fix_sequence(table_name)
                db.insert_dataframe(out, table_name, conflict_resolution='update')
            else:
                raise
        return len(out)

    for cat in ['rpn', 'binning', 'dominance', 'signals', 'advanced']:
        feats = categories[cat]
        order = registry.get_execution_order(feats)
        current = working.copy()
        for name in order:
            feat = registry.get_feature(name)
            if feat is None:
                continue
            try:
                current = feat.calculate(current)
            except Exception as e:
                print(f"Feature {name} error: {e}")
                continue
        # Store with schema-safe subset
        stored = store_category(current, table_names[cat])
        print(f"Stored category {cat} ({stored} rows)")
        # Update working df for next categories
        working = current

    print('Backfill complete.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

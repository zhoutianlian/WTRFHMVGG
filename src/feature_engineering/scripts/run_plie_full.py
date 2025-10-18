#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import json


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.data_management.config_manager import ConfigManager
    from src.data_management.database_manager import DatabaseManager
    from src.feature_engineering.features.plie_features import PLIEFeature

    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())

    df = db.read_data(
        """
        SELECT time, price, fll_cwt_kf, fsl_cwt_kf
        FROM btc_10min_liquidation
        ORDER BY time
        """
    )
    if df.empty:
        print(json.dumps({'status': 'failed', 'error': 'btc_10min_liquidation is empty'}))
        return 2

    plie = PLIEFeature()
    total = 0
    batch = 100000
    import math
    n_batches = math.ceil(len(df)/batch)
    for i in range(0, len(df), batch):
        part = df.iloc[i:i+batch].copy()
        res_df = plie.calculate(part)
        cols = [
            'time', 'P_eff_L', 'P_eff_S', 'NetP_eff', 'TotalP_eff',
            'NetP_eff_Bin', 'TotalP_eff_Bin', 'CompositeState',
            'Future_Return', 'PLIE', 'PLIE_kalman', 'PLIE_real', 'plie_level',
            'PLIE_real_kalman', 'PLIE_diff_kalman'
        ]
        exist_cols = [c for c in cols if c in res_df.columns]
        store = res_df[['time'] + [c for c in exist_cols if c != 'time']].copy()
        db.insert_dataframe(store, 'btc_plie', conflict_resolution='update')
        total += len(store)
        print(json.dumps({'batch': i//batch + 1, 'batches': n_batches, 'stored': len(store)}))

    print(json.dumps({'status': 'success', 'plie_records': total}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

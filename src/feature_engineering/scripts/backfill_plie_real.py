#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys
import pandas as pd


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.data_management.config_manager import ConfigManager
    from src.data_management.database_manager import DatabaseManager
    from src.feature_engineering.features.plie_features import PLIEFeature

    parser = argparse.ArgumentParser(description='Backfill PLIE_real and related fields')
    parser.add_argument('--days', type=int, default=None, help='Only backfill last N days')
    args = parser.parse_args()

    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())

    now = datetime.now()
    if args.days and args.days > 0:
        start, end = now - timedelta(days=args.days), now
    else:
        q = "SELECT MIN(time) AS min_t, MAX(time) AS max_t FROM btc_10min_liquidation"
        df_rng = db.read_data(q)
        if df_rng.empty or df_rng.loc[0, 'min_t'] is None or df_rng.loc[0, 'max_t'] is None:
            print('btc_10min_liquidation has no data')
            return 2
        start, end = df_rng.loc[0, 'min_t'], df_rng.loc[0, 'max_t']

    cur = start
    total = 0
    pl = PLIEFeature()
    while cur < end:
        nxt = min(cur + timedelta(days=45), end)
        df = db.read_data(
            """
            SELECT time, price, fll_cwt_kf, fsl_cwt_kf
            FROM btc_10min_liquidation
            WHERE time >= %s AND time <= %s
            ORDER BY time
            """,
            (cur, nxt)
        )
        if df.empty:
            cur = nxt
            continue
        res = pl.calculate(df)
        cols = [
            'time', 'P_eff_L', 'P_eff_S', 'NetP_eff', 'TotalP_eff',
            'NetP_eff_Bin', 'TotalP_eff_Bin', 'CompositeState',
            'Future_Return', 'PLIE', 'PLIE_kalman', 'PLIE_real', 'plie_level',
            'PLIE_real_kalman', 'PLIE_diff_kalman'
        ]
        exist = [c for c in cols if c in res.columns]
        store = res[['time'] + [c for c in exist if c != 'time']].copy()
        db.insert_dataframe(store, 'btc_plie', conflict_resolution='update')
        total += len(store)
        cur = nxt

    print({'status': 'success', 'rows': total})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

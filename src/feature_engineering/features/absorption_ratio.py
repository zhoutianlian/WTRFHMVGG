"""
Absorption Ratio Feature (PLIE-derived)
======================================

Computes a categorical absorption type (abs_type) at 10-minute frequency
from PLIE-derived signal and price dynamics.

Inputs (from DB):
- time (TIMESTAMP)
- PLIE_diff_kalman (NUMERIC)
- price (NUMERIC)  [from btc_10min_liquidation]

Output:
- abs_type (VARCHAR): one of {'Absorb', 'Amplify', 'Neutral'}

Method (robust, causal-friendly):
- Compute 10-min price return: r_t = price.diff() / price.shift(1)
- Compute rolling z-scores for r_t and PLIE_diff_kalman over a 6-hour window (36 bars)
- Compute alignment and magnitude ratio:
    alignment = sign(r_t) * sign(PLIE_diff_kalman)
    ratio = |z(r_t)| / (|z(PLIE_diff_kalman)| + 1e-6)
- Classify:
    if alignment < 0: 'Absorb'
    elif alignment > 0 and ratio > 1.0: 'Amplify'
    else: 'Neutral'

Note: This design is resilient to scale differences and does not use lookahead.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List

from .base import BaseAdvancedFeature


class AbsorptionRatioFeature(BaseAdvancedFeature):
    def __init__(self):
        super().__init__('absorption_ratio')
        self.required_columns = ['time', 'PLIE_diff_kalman', 'price']

    def validate_input(self, df: pd.DataFrame) -> bool:
        # Allow lowercase alias for column naming from PostgreSQL normalization
        cols = set(df.columns)
        if 'PLIE_diff_kalman' not in cols and 'plie_diff_kalman' in cols:
            df['PLIE_diff_kalman'] = df['plie_diff_kalman']
            cols = set(df.columns)
        missing = [c for c in self.required_columns if c not in cols]
        if missing:
            self.logger.error(f"Missing required columns: {missing}")
            return False
        return True

    def _rolling_zscore(self, s: pd.Series, window: int = 36) -> pd.Series:
        mean = s.rolling(window=window, min_periods=max(8, window // 8)).mean()
        std = s.rolling(window=window, min_periods=max(8, window // 8)).std(ddof=0)
        return (s - mean) / (std + 1e-9)

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        self.log_calculation_start()
        if not self.validate_input(df):
            return pd.DataFrame()

        data = df[['time', 'PLIE_diff_kalman', 'price']].copy()
        data = data.sort_values('time').reset_index(drop=True)
        data['price'] = pd.to_numeric(data['price'], errors='coerce')
        data['PLIE_diff_kalman'] = pd.to_numeric(data['PLIE_diff_kalman'], errors='coerce')
        data.dropna(subset=['price', 'PLIE_diff_kalman'], inplace=True)

        # 10-min return
        data['ret'] = data['price'].pct_change()

        # Rolling z-scores to normalize magnitudes
        data['z_ret'] = self._rolling_zscore(data['ret'])
        data['z_plie'] = self._rolling_zscore(data['PLIE_diff_kalman'])

        # Alignment and ratio
        sign_ret = np.sign(data['ret'].fillna(0.0))
        sign_plie = np.sign(data['PLIE_diff_kalman'].fillna(0.0))
        alignment = sign_ret * sign_plie
        ratio = (data['z_ret'].abs()) / (data['z_plie'].abs() + 1e-6)

        # Classification
        cond_absorb = alignment < 0
        cond_amplify = (alignment > 0) & (ratio > 1.0)
        abs_type = np.where(cond_absorb, 'Absorb', np.where(cond_amplify, 'Amplify', 'Neutral'))
        out = pd.DataFrame({'time': data['time'], 'abs_type': abs_type})

        # Drop rows without classification time if any NaNs
        out = out.dropna(subset=['time'])
        out = out.drop_duplicates(subset=['time'])

        self.log_calculation_end(out, ['abs_type'])
        return out

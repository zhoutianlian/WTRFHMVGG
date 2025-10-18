from __future__ import annotations

from typing import Dict, Optional, Set, List
from .table_feature_visualizer import TableFeatureVisualizer
from .base import VizTheme


def create_advanced_visualizer(**kwargs) -> TableFeatureVisualizer:
    # Exclude only non-numeric management columns
    exclude: Set[str] = set()
    preferred: List[str] = [
        # representative anchors first (will include more automatically)
        'price_kama', 'fll_kama', 'fsl_kama',
        'price_macd', 'price_macd_signal', 'price_macd_histogram',
        'price_rsi', 'price_stoch_k', 'price_stoch_d',
        'vol_adaptive', 'vol_garch',
        'kalman_slope',
        'price_skewness', 'price_kurtosis', 'price_jarque_bera', 'price_cv',
        'fll_velocity', 'fll_acceleration', 'price_velocity', 'price_acceleration',
    ]
    colors: Dict[str, str] = {
        'price_kama': VizTheme.colors['primary'],
        'fll_kama': VizTheme.colors['secondary'],
        'fsl_kama': VizTheme.colors['accent'],
        'vol_adaptive': VizTheme.colors['warning'],
        'vol_garch': VizTheme.colors['danger'],
        'price_rsi': VizTheme.colors['success'],
        'kalman_slope': VizTheme.colors['primary'],
    }
    return TableFeatureVisualizer(
        table_name='btc_features_advanced',
        output_filename='advanced_visualization.html',
        page_title='Advanced Feature Visualization (btc_features_advanced)',
        exclude_columns=exclude,
        preferred_order=preferred,
        color_map=colors,
        **kwargs,
    )


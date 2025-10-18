from __future__ import annotations

from typing import Dict, Optional, Set, List
from .table_feature_visualizer import TableFeatureVisualizer
from .base import VizTheme


def create_signals_visualizer(**kwargs) -> TableFeatureVisualizer:
    exclude: Set[str] = {'signal_class'}
    preferred: List[str] = [
        'hit_ceiling_bottom', 'reverse_ceiling_bottom', 'signal_l1', 'signal_l2', 'signal_l3',
    ]
    colors: Dict[str, str] = {
        'hit_ceiling_bottom': VizTheme.colors['primary'],
        'reverse_ceiling_bottom': VizTheme.colors['danger'],
        'signal_l1': VizTheme.colors['secondary'],
        'signal_l2': VizTheme.colors['accent'],
        'signal_l3': VizTheme.colors['success'],
    }
    return TableFeatureVisualizer(
        table_name='btc_features_signals',
        output_filename='signals_visualization.html',
        page_title='Signals Feature Visualization (btc_features_signals)',
        exclude_columns=exclude,
        preferred_order=preferred,
        color_map=colors,
        **kwargs,
    )


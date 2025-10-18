from __future__ import annotations

from typing import Dict, Optional, Set, List
from .table_feature_visualizer import TableFeatureVisualizer
from .base import VizTheme


def create_dominance_visualizer(**kwargs) -> TableFeatureVisualizer:
    exclude: Set[str] = {'dominance_class'}
    preferred: List[str] = [
        'dominance', 'dominance_last', 'dominance_duration', 'dominance_duration_total', 'dominance_time',
        'is_keep', 'is_strengthen',
    ]
    colors: Dict[str, str] = {
        'dominance': VizTheme.colors['primary'],
        'dominance_last': VizTheme.colors['secondary'],
        'dominance_duration': VizTheme.colors['accent'],
        'dominance_duration_total': VizTheme.colors['warning'],
        'dominance_time': VizTheme.colors['success'],
        'is_keep': VizTheme.colors['primary'],
        'is_strengthen': VizTheme.colors['danger'],
    }
    return TableFeatureVisualizer(
        table_name='btc_features_dominance',
        output_filename='dominance_visualization.html',
        page_title='Dominance Feature Visualization (btc_features_dominance)',
        exclude_columns=exclude,
        preferred_order=preferred,
        color_map=colors,
        **kwargs,
    )


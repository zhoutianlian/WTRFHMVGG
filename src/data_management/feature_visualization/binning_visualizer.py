from __future__ import annotations

from typing import Dict, Optional, Set, List
from .table_feature_visualizer import TableFeatureVisualizer
from .base import VizTheme


def create_binning_visualizer(**kwargs) -> TableFeatureVisualizer:
    preferred: List[str] = ['bin_index', 'bin_momentum', 'bin_turn', 'bin_mm_direction']
    colors: Dict[str, str] = {
        'bin_index': VizTheme.colors['primary'],
        'bin_momentum': VizTheme.colors['secondary'],
        'bin_turn': VizTheme.colors['warning'],
        'bin_mm_direction': VizTheme.colors['accent'],
    }
    return TableFeatureVisualizer(
        table_name='btc_features_bin',
        output_filename='binning_visualization.html',
        page_title='Binning Feature Visualization (btc_features_bin)',
        preferred_order=preferred,
        color_map=colors,
        **kwargs,
    )


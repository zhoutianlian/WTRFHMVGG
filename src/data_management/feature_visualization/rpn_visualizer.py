from __future__ import annotations

from typing import Dict, Optional, Set, List
from .table_feature_visualizer import TableFeatureVisualizer
from .base import VizTheme


def create_rpn_visualizer(**kwargs) -> TableFeatureVisualizer:
    exclude: Set[str] = {'corr_case'}  # categorical
    preferred: List[str] = [
        'price', 'risk_priority_number',
        'lld_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf', 'diff_ls_cwt_kf',
        'lld_cwt_kf_smooth', 'diff_ls_smooth', 'delta_fll', 'delta_fsl', 'is_rpn_extreme',
    ]
    colors: Dict[str, str] = {
        'price': VizTheme.colors['primary'],
        'risk_priority_number': VizTheme.colors['secondary'],
        'lld_cwt_kf': VizTheme.colors['accent'],
        'fll_cwt_kf': VizTheme.colors['warning'],
        'fsl_cwt_kf': VizTheme.colors['success'],
        'diff_ls_cwt_kf': VizTheme.colors['danger'],
    }
    return TableFeatureVisualizer(
        table_name='btc_features_rpn',
        output_filename='rpn_visualization.html',
        page_title='RPN Feature Visualization (btc_features_rpn)',
        exclude_columns=exclude,
        preferred_order=preferred,
        color_map=colors,
        **kwargs,
    )


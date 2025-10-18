"""
Statistical Analysis Configuration
=================================

Configuration settings for statistical analysis of Bitcoin features.
"""

from typing import Dict, List, Any
from pathlib import Path

# Default configuration for statistical analysis
STATISTICS_CONFIG = {
    # Data source configuration
    'data_source': {
        'type': 'csv',  # 'csv' or 'database'
        'data_dir': 'processed_features',
        'raw_data_dir': 'data',
        'output_dir': 'statistical_analysis'
    },
    
    # Feature categories and their mappings
    'feature_categories': {
        'rpn': {
            'file': 'rpn_features_processed.csv',
            'description': 'Risk Priority Number and CWT/Kalman features',
            'key_columns': [
                'risk_priority_number', 'lld_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf',
                'diff_ls_cwt_kf', 'lld_cwt_kf_smooth', 'diff_ls_smooth',
                'delta_fll', 'delta_fsl', 'is_rpn_extreme'
            ]
        },
        'signal': {
            'file': 'signal_features_processed.csv', 
            'description': 'Trading signals and technical indicators',
            'key_columns': [
                'signal_l1', 'signal_l2', 'signal_l3',
                'hit_ceiling_bottom', 'reverse_ceiling_bottom'
            ]
        },
        'price': {
            'file': 'price_data.csv',
            'description': 'Basic price and market data',
            'key_columns': [
                'price_usd', 'market_cap'
            ]
        },
        'dominance': {
            'file': 'dominance_features.csv',
            'description': 'Market dominance patterns',
            'key_columns': [
                'btc_dominance', 'circulating_supply', 'active_addresses'
            ]
        },
        'transfer_volume': {
            'file': 'transfer_volume_features.csv',
            'description': 'Transfer volume and exchange flows',
            'key_columns': [
                'transfer_volume', 'exchange_inflow', 'exchange_outflow'
            ]
        }
    },
    
    # Statistical analysis parameters
    'analysis': {
        'min_data_points': 100,
        'confidence_levels': [0.90, 0.95, 0.99],
        'var_quantiles': [0.01, 0.05],
        'distribution_bins': 50,
        'rolling_window_sizes': [24, 168, 720],  # 1 day, 1 week, 1 month (hours)
        'correlation_threshold': 0.7,
        'outlier_methods': ['iqr', 'z_score', 'modified_z_score'],
        'outlier_thresholds': {'iqr': 1.5, 'z_score': 3.0, 'modified_z_score': 3.5}
    },
    
    # Visualization settings
    'visualization': {
        'theme': 'plotly_dark',
        'color_palette': {
            'primary': '#58a6ff',
            'secondary': '#f0f6fc', 
            'accent': '#00D4FF',
            'success': '#3fb950',
            'warning': '#d29922',
            'danger': '#f85149',
            'categories': {
                'rpn': '#ff6b6b',
                'signal': '#4ecdc4', 
                'price': '#45b7d1',
                'dominance': '#f9ca24',
                'transfer_volume': '#6c5ce7',
                'advanced': '#fd79a8'
            }
        },
        'plot_dimensions': {
            'width': 800,
            'height': 600,
            'dashboard_height': 1200
        },
        'export_formats': ['html', 'png', 'pdf']
    },
    
    # Risk metrics configuration
    'risk_metrics': {
        'annualization_factor': 252 * 24,  # Hours per year
        'var_confidence_levels': [0.01, 0.05],
        'max_drawdown_periods': [24, 168, 720],  # Hours
        'volatility_estimation': 'ewm',  # 'standard', 'ewm', 'garch'
        'ewm_span': 24
    },
    
    # Statistical tests configuration
    'statistical_tests': {
        'normality': {
            'methods': ['shapiro', 'kolmogorov_smirnov', 'jarque_bera'],
            'significance_level': 0.05
        },
        'stationarity': {
            'methods': ['adf', 'kpss'],
            'significance_level': 0.05
        },
        'independence': {
            'methods': ['ljung_box', 'durbin_watson'],
            'lags': [1, 5, 10]
        }
    },
    
    # Output configuration
    'output': {
        'export_formats': ['json', 'csv', 'html'],
        'include_visualizations': True,
        'create_executive_summary': True,
        'generate_recommendations': True
    }
}

def get_statistics_config() -> Dict[str, Any]:
    """Get the complete statistics configuration"""
    return STATISTICS_CONFIG.copy()

def get_feature_config(category: str) -> Dict[str, Any]:
    """Get configuration for a specific feature category"""
    return STATISTICS_CONFIG['feature_categories'].get(category, {})

def get_visualization_config() -> Dict[str, Any]:
    """Get visualization configuration"""
    return STATISTICS_CONFIG['visualization'].copy()

def get_analysis_config() -> Dict[str, Any]:
    """Get analysis parameters configuration"""
    return STATISTICS_CONFIG['analysis'].copy()
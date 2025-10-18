"""
Statistical Analysis Module for BTC Features
===========================================

This module provides comprehensive statistical analysis capabilities for all
Bitcoin feature categories including distribution analysis, risk metrics,
normality testing, and advanced visualizations.
"""

from .analyzer import FeatureStatisticalAnalyzer
from .statistical_cis import (
    analyze_time_series, fit_t_distribution, fit_gaussian_mixture,
    test_normality, create_beautiful_distribution_plot,
    create_executive_dashboard, create_comparison_plot
)

__all__ = [
    'FeatureStatisticalAnalyzer',
    'analyze_time_series',
    'fit_t_distribution', 
    'fit_gaussian_mixture',
    'test_normality',
    'create_beautiful_distribution_plot',
    'create_executive_dashboard',
    'create_comparison_plot'
]
"""
Statistical Analysis Functions with Confidence Intervals
======================================================

Comprehensive statistical analysis functions for time series data,
distribution fitting, normality testing, and advanced visualizations.
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.stats import t, norm, jarque_bera, shapiro, kstest
from scipy.optimize import minimize_scalar
from sklearn.mixture import GaussianMixture
from typing import Dict, List, Any, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging

logger = logging.getLogger(__name__)

def analyze_time_series(df: pd.DataFrame, 
                       time_col: str = 'time', 
                       value_col: str = 'value',
                       seasonal_periods: Optional[int] = None) -> Dict[str, Any]:
    """
    Comprehensive time series analysis
    
    Args:
        df: DataFrame with time series data
        time_col: Name of time column
        value_col: Name of value column
        seasonal_periods: Number of periods for seasonality analysis
        
    Returns:
        Dictionary with time series analysis results
    """
    try:
        if len(df) < 10:
            return {'error': 'Insufficient data points for time series analysis'}
        
        # Ensure data is sorted by time
        df_sorted = df.sort_values(time_col).copy()
        values = df_sorted[value_col].dropna()
        
        if len(values) < 10:
            return {'error': 'Insufficient valid data points'}
        
        # Basic time series statistics
        analysis = {
            'data_points': len(values),
            'time_range': {
                'start': df_sorted[time_col].min().isoformat() if hasattr(df_sorted[time_col].min(), 'isoformat') else str(df_sorted[time_col].min()),
                'end': df_sorted[time_col].max().isoformat() if hasattr(df_sorted[time_col].max(), 'isoformat') else str(df_sorted[time_col].max())
            },
            'basic_stats': {
                'mean': float(values.mean()),
                'std': float(values.std()),
                'min': float(values.min()),
                'max': float(values.max()),
                'median': float(values.median()),
                'skewness': float(values.skew()),
                'kurtosis': float(values.kurtosis())
            }
        }
        
        # Trend analysis using linear regression
        try:
            x = np.arange(len(values))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)
            
            analysis['trend'] = {
                'slope': float(slope),
                'r_squared': float(r_value ** 2),
                'p_value': float(p_value),
                'trend_direction': 'upward' if slope > 0 else 'downward' if slope < 0 else 'flat',
                'trend_strength': 'strong' if abs(r_value) > 0.7 else 'moderate' if abs(r_value) > 0.3 else 'weak'
            }
        except Exception as e:
            analysis['trend'] = {'error': f'Trend analysis failed: {str(e)}'}
        
        # Volatility analysis
        try:
            returns = values.pct_change().dropna()
            if len(returns) > 1:
                analysis['volatility'] = {
                    'returns_mean': float(returns.mean()),
                    'returns_std': float(returns.std()),
                    'volatility_annualized': float(returns.std() * np.sqrt(252 * 24)),  # Assuming hourly data
                    'volatility_rolling_7d': float(returns.rolling(window=168).std().mean()) if len(returns) > 168 else None,
                    'volatility_rolling_30d': float(returns.rolling(window=720).std().mean()) if len(returns) > 720 else None
                }
        except Exception as e:
            analysis['volatility'] = {'error': f'Volatility analysis failed: {str(e)}'}
        
        # Autocorrelation analysis
        try:
            from scipy.stats import pearsonr
            
            lags = [1, 2, 6, 12, 24, 168] if len(values) > 200 else [1, 2, 6, 12]
            autocorr = {}
            
            for lag in lags:
                if len(values) > lag:
                    corr, p_val = pearsonr(values[:-lag], values[lag:])
                    autocorr[f'lag_{lag}'] = {
                        'correlation': float(corr),
                        'p_value': float(p_val),
                        'significant': p_val < 0.05
                    }
            
            analysis['autocorrelation'] = autocorr
        except Exception as e:
            analysis['autocorrelation'] = {'error': f'Autocorrelation analysis failed: {str(e)}'}
        
        # Stationarity test (Augmented Dickey-Fuller)
        try:
            from scipy.stats import adfuller
            
            adf_result = adfuller(values)
            analysis['stationarity'] = {
                'adf_statistic': float(adf_result[0]),
                'adf_p_value': float(adf_result[1]),
                'is_stationary': adf_result[1] < 0.05,
                'critical_values': {k: float(v) for k, v in adf_result[4].items()}
            }
        except Exception as e:
            analysis['stationarity'] = {'error': f'Stationarity test failed: {str(e)}'}
        
        return analysis
        
    except Exception as e:
        logger.error(f"Time series analysis failed: {e}")
        return {'error': str(e)}

def fit_t_distribution(data: np.ndarray) -> Dict[str, Any]:
    """
    Fit Student's t-distribution to data
    
    Args:
        data: Array of data points
        
    Returns:
        Dictionary with t-distribution parameters and fit statistics
    """
    try:
        data_clean = data[~np.isnan(data)]
        if len(data_clean) < 10:
            return {'error': 'Insufficient data for t-distribution fitting'}
        
        # Fit t-distribution
        params = t.fit(data_clean)
        df_param, loc_param, scale_param = params
        
        # Calculate fit statistics
        fitted_data = t.pdf(np.sort(data_clean), df_param, loc_param, scale_param)
        
        # Kolmogorov-Smirnov test for goodness of fit
        ks_stat, ks_p_value = kstest(data_clean, lambda x: t.cdf(x, df_param, loc_param, scale_param))
        
        # Calculate confidence intervals
        confidence_levels = [0.90, 0.95, 0.99]
        confidence_intervals = {}
        
        for conf_level in confidence_levels:
            alpha = 1 - conf_level
            lower = t.ppf(alpha/2, df_param, loc_param, scale_param)
            upper = t.ppf(1 - alpha/2, df_param, loc_param, scale_param)
            confidence_intervals[f'{int(conf_level*100)}%'] = {
                'lower': float(lower),
                'upper': float(upper)
            }
        
        return {
            'parameters': {
                'degrees_of_freedom': float(df_param),
                'location': float(loc_param),
                'scale': float(scale_param)
            },
            'fit_quality': {
                'ks_statistic': float(ks_stat),
                'ks_p_value': float(ks_p_value),
                'good_fit': ks_p_value > 0.05
            },
            'confidence_intervals': confidence_intervals,
            'summary_stats': {
                'mean': float(t.mean(df_param, loc_param, scale_param)),
                'variance': float(t.var(df_param, loc_param, scale_param)),
                'skewness': float(t.stats(df_param, moments='s')),
                'kurtosis': float(t.stats(df_param, moments='k'))
            }
        }
        
    except Exception as e:
        logger.error(f"T-distribution fitting failed: {e}")
        return {'error': str(e)}

def fit_gaussian_mixture(data: np.ndarray, n_components: int = 2) -> Dict[str, Any]:
    """
    Fit Gaussian Mixture Model to data
    
    Args:
        data: Array of data points
        n_components: Number of Gaussian components
        
    Returns:
        Dictionary with GMM parameters and fit statistics
    """
    try:
        data_clean = data[~np.isnan(data)].reshape(-1, 1)
        if len(data_clean) < 20:
            return {'error': 'Insufficient data for Gaussian mixture fitting'}
        
        # Fit GMM with different components and select best
        best_aic = np.inf
        best_model = None
        best_n_components = 1
        
        for n in range(1, min(5, len(data_clean) // 10) + 1):
            try:
                gmm = GaussianMixture(n_components=n, random_state=42)
                gmm.fit(data_clean)
                
                aic = gmm.aic(data_clean)
                if aic < best_aic:
                    best_aic = aic
                    best_model = gmm
                    best_n_components = n
            except:
                continue
        
        if best_model is None:
            return {'error': 'Failed to fit Gaussian mixture model'}
        
        # Extract parameters
        components = []
        for i in range(best_n_components):
            components.append({
                'weight': float(best_model.weights_[i]),
                'mean': float(best_model.means_[i][0]),
                'std': float(np.sqrt(best_model.covariances_[i][0][0]))
            })
        
        # Calculate log-likelihood and information criteria
        log_likelihood = best_model.score(data_clean) * len(data_clean)
        bic = best_model.bic(data_clean)
        
        return {
            'n_components': best_n_components,
            'components': components,
            'fit_quality': {
                'log_likelihood': float(log_likelihood),
                'aic': float(best_aic),
                'bic': float(bic),
                'converged': best_model.converged_
            },
            'cluster_predictions': best_model.predict(data_clean).tolist()
        }
        
    except Exception as e:
        logger.error(f"Gaussian mixture fitting failed: {e}")
        return {'error': str(e)}

def test_normality(data: np.ndarray) -> Dict[str, Any]:
    """
    Perform multiple normality tests on data
    
    Args:
        data: Array of data points
        
    Returns:
        Dictionary with normality test results
    """
    try:
        data_clean = data[~np.isnan(data)]
        if len(data_clean) < 8:
            return {'error': 'Insufficient data for normality testing'}
        
        tests = {}
        
        # Shapiro-Wilk test (recommended for small samples)
        if len(data_clean) <= 5000:  # Shapiro-Wilk has sample size limitations
            try:
                sw_stat, sw_p = shapiro(data_clean)
                tests['shapiro_wilk'] = {
                    'statistic': float(sw_stat),
                    'p_value': float(sw_p),
                    'is_normal': sw_p > 0.05,
                    'interpretation': 'Normal' if sw_p > 0.05 else 'Non-normal'
                }
            except Exception as e:
                tests['shapiro_wilk'] = {'error': str(e)}
        
        # Kolmogorov-Smirnov test
        try:
            # Normalize data for KS test
            data_normalized = (data_clean - np.mean(data_clean)) / np.std(data_clean)
            ks_stat, ks_p = kstest(data_normalized, 'norm')
            
            tests['kolmogorov_smirnov'] = {
                'statistic': float(ks_stat),
                'p_value': float(ks_p),
                'is_normal': ks_p > 0.05,
                'interpretation': 'Normal' if ks_p > 0.05 else 'Non-normal'
            }
        except Exception as e:
            tests['kolmogorov_smirnov'] = {'error': str(e)}
        
        # Jarque-Bera test
        try:
            jb_stat, jb_p = jarque_bera(data_clean)
            tests['jarque_bera'] = {
                'statistic': float(jb_stat),
                'p_value': float(jb_p),
                'is_normal': jb_p > 0.05,
                'interpretation': 'Normal' if jb_p > 0.05 else 'Non-normal'
            }
        except Exception as e:
            tests['jarque_bera'] = {'error': str(e)}
        
        # Overall assessment
        valid_tests = [test for test in tests.values() if 'error' not in test]
        if valid_tests:
            normal_count = sum(1 for test in valid_tests if test.get('is_normal', False))
            tests['overall'] = {
                'consensus': 'Normal' if normal_count > len(valid_tests) / 2 else 'Non-normal',
                'confidence': f"{normal_count}/{len(valid_tests)} tests indicate normality"
            }
        
        return tests
        
    except Exception as e:
        logger.error(f"Normality testing failed: {e}")
        return {'error': str(e)}

def create_beautiful_distribution_plot(data: np.ndarray, 
                                     title: str = "Data Distribution",
                                     show_fit: bool = True) -> Optional[go.Figure]:
    """
    Create comprehensive distribution plot with fitted distributions
    
    Args:
        data: Array of data points
        title: Plot title
        show_fit: Whether to show fitted distribution curves
        
    Returns:
        Plotly figure object
    """
    try:
        data_clean = data[~np.isnan(data)]
        if len(data_clean) < 10:
            logger.warning("Insufficient data for distribution plot")
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Histogram with Fitted Distributions',
                'Q-Q Plot (Normal)',
                'Box Plot', 
                'Density Comparison'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Histogram with fitted distributions
        fig.add_trace(
            go.Histogram(
                x=data_clean,
                nbinsx=50,
                opacity=0.7,
                name='Data',
                marker_color='#58a6ff'
            ),
            row=1, col=1
        )
        
        if show_fit:
            # Fit normal distribution
            mu, sigma = norm.fit(data_clean)
            x_range = np.linspace(data_clean.min(), data_clean.max(), 100)
            
            # Scale normal PDF to match histogram
            hist, bin_edges = np.histogram(data_clean, bins=50)
            bin_width = bin_edges[1] - bin_edges[0]
            scale_factor = len(data_clean) * bin_width
            
            normal_pdf = norm.pdf(x_range, mu, sigma) * scale_factor
            
            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=normal_pdf,
                    mode='lines',
                    name='Normal Fit',
                    line=dict(color='#f85149', width=2)
                ),
                row=1, col=1
            )
            
            # Fit t-distribution if possible
            try:
                t_params = t.fit(data_clean)
                t_pdf = t.pdf(x_range, *t_params) * scale_factor
                
                fig.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=t_pdf,
                        mode='lines',
                        name='t-Distribution Fit',
                        line=dict(color='#3fb950', width=2)
                    ),
                    row=1, col=1
                )
            except:
                pass
        
        # 2. Q-Q Plot
        try:
            from scipy.stats import probplot
            qq_result = probplot(data_clean, dist="norm", plot=None)
            theoretical_quantiles, sample_quantiles = qq_result[0]
            
            fig.add_trace(
                go.Scatter(
                    x=theoretical_quantiles,
                    y=sample_quantiles,
                    mode='markers',
                    name='Data Points',
                    marker=dict(color='#58a6ff', size=4)
                ),
                row=1, col=2
            )
            
            # Add reference line
            min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
            max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
            
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Perfect Normal',
                    line=dict(color='#f85149', dash='dash')
                ),
                row=1, col=2
            )
        except:
            pass
        
        # 3. Box Plot
        fig.add_trace(
            go.Box(
                y=data_clean,
                name='Distribution',
                marker_color='#58a6ff'
            ),
            row=2, col=1
        )
        
        # 4. Kernel Density Estimation
        try:
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(data_clean)
            x_range = np.linspace(data_clean.min(), data_clean.max(), 100)
            kde_values = kde(x_range)
            
            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=kde_values,
                    mode='lines',
                    name='KDE',
                    line=dict(color='#58a6ff', width=2),
                    fill='tonexty'
                ),
                row=2, col=2
            )
            
            # Compare with normal distribution
            if show_fit:
                mu, sigma = norm.fit(data_clean)
                normal_pdf_normalized = norm.pdf(x_range, mu, sigma)
                
                fig.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=normal_pdf_normalized,
                        mode='lines',
                        name='Normal PDF',
                        line=dict(color='#f85149', width=2, dash='dash')
                    ),
                    row=2, col=2
                )
        except:
            pass
        
        # Update layout
        fig.update_layout(
            title=title,
            template='plotly_dark',
            height=800,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Value", row=1, col=1)
        fig.update_yaxes(title_text="Frequency", row=1, col=1)
        fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2)
        fig.update_yaxes(title_text="Sample Quantiles", row=1, col=2)
        fig.update_yaxes(title_text="Value", row=2, col=1)
        fig.update_xaxes(title_text="Value", row=2, col=2)
        fig.update_yaxes(title_text="Density", row=2, col=2)
        
        return fig
        
    except Exception as e:
        logger.error(f"Distribution plot creation failed: {e}")
        return None

def create_executive_dashboard(analysis_results: Dict[str, Any]) -> Optional[go.Figure]:
    """
    Create executive dashboard with key insights
    
    Args:
        analysis_results: Complete analysis results dictionary
        
    Returns:
        Plotly figure object
    """
    try:
        if not analysis_results or 'categories' not in analysis_results:
            return None
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Feature Volatility Comparison',
                'Risk Metrics Overview',
                'Distribution Types by Category', 
                'Statistical Test Results',
                'Key Performance Indicators',
                'Correlation Heatmap'
            ],
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}]
            ]
        )
        
        # Extract data for visualizations
        categories = []
        volatilities = []
        risk_metrics = []
        normality_results = []
        
        for category, cat_data in analysis_results.get('categories', {}).items():
            if 'error' in cat_data:
                continue
            
            features = cat_data.get('features', {})
            for feature_name, feature_data in features.items():
                if 'error' in feature_data:
                    continue
                
                categories.append(f"{category}.{feature_name}")
                
                # Extract volatility
                basic_stats = feature_data.get('basic_stats', {})
                cv = basic_stats.get('cv', 0)
                volatilities.append(cv)
                
                # Extract risk metrics
                risk_data = feature_data.get('risk_metrics', {})
                vol = risk_data.get('volatility', 0)
                risk_metrics.append(vol)
                
                # Extract normality test results
                normality = feature_data.get('normality_tests', {})
                overall = normality.get('overall', {})
                is_normal = 1 if overall.get('consensus') == 'Normal' else 0
                normality_results.append(is_normal)
        
        # 1. Volatility comparison
        if volatilities:
            top_10_idx = sorted(range(len(volatilities)), key=lambda i: volatilities[i], reverse=True)[:10]
            
            fig.add_trace(
                go.Bar(
                    x=[categories[i] for i in top_10_idx],
                    y=[volatilities[i] for i in top_10_idx],
                    name='Coefficient of Variation',
                    marker_color='#58a6ff'
                ),
                row=1, col=1
            )
        
        # 2. Risk metrics
        if risk_metrics:
            fig.add_trace(
                go.Scatter(
                    x=categories,
                    y=risk_metrics,
                    mode='markers',
                    name='Volatility',
                    marker=dict(
                        color=risk_metrics,
                        colorscale='Reds',
                        size=8,
                        showscale=True
                    )
                ),
                row=1, col=2
            )
        
        # 3. Distribution types
        if normality_results:
            normal_count = sum(normality_results)
            non_normal_count = len(normality_results) - normal_count
            
            fig.add_trace(
                go.Pie(
                    labels=['Normal', 'Non-Normal'],
                    values=[normal_count, non_normal_count],
                    name='Distribution Types'
                ),
                row=2, col=1
            )
        
        # 4. Category-wise statistics
        category_stats = {}
        for category, cat_data in analysis_results.get('categories', {}).items():
            if 'error' not in cat_data:
                features = cat_data.get('features', {})
                category_stats[category] = len(features)
        
        if category_stats:
            fig.add_trace(
                go.Bar(
                    x=list(category_stats.keys()),
                    y=list(category_stats.values()),
                    name='Feature Count',
                    marker_color='#3fb950'
                ),
                row=2, col=2
            )
        
        # 5. KPIs
        executive_summary = analysis_results.get('executive_summary', {})
        kpis = [
            ('Total Features', executive_summary.get('total_features', 0)),
            ('Successful Analyses', executive_summary.get('successful_analyses', 0)),
            ('Failed Analyses', executive_summary.get('failed_analyses', 0))
        ]
        
        fig.add_trace(
            go.Bar(
                x=[kpi[0] for kpi in kpis],
                y=[kpi[1] for kpi in kpis],
                name='KPIs',
                marker_color=['#58a6ff', '#3fb950', '#f85149']
            ),
            row=3, col=1
        )
        
        # Update layout
        fig.update_layout(
            title='Executive Statistical Analysis Dashboard',
            template='plotly_dark',
            height=1200,
            showlegend=False
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"Executive dashboard creation failed: {e}")
        return None

def create_comparison_plot(data_dict: Dict[str, np.ndarray], 
                          title: str = "Feature Comparison") -> Optional[go.Figure]:
    """
    Create comparison plot for multiple features
    
    Args:
        data_dict: Dictionary mapping feature names to data arrays
        title: Plot title
        
    Returns:
        Plotly figure object
    """
    try:
        if not data_dict:
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Time Series Overlay',
                'Distribution Comparison',
                'Statistical Summary',
                'Correlation Matrix'
            ]
        )
        
        # Colors for different features
        colors = ['#58a6ff', '#f85149', '#3fb950', '#d29922', '#6c5ce7', '#fd79a8']
        
        # 1. Time series overlay
        for i, (name, data) in enumerate(data_dict.items()):
            if len(data) > 0:
                fig.add_trace(
                    go.Scatter(
                        y=data,
                        name=name,
                        line=dict(color=colors[i % len(colors)])
                    ),
                    row=1, col=1
                )
        
        # 2. Distribution comparison (box plots)
        for i, (name, data) in enumerate(data_dict.items()):
            if len(data) > 0:
                fig.add_trace(
                    go.Box(
                        y=data,
                        name=name,
                        marker_color=colors[i % len(colors)]
                    ),
                    row=1, col=2
                )
        
        # 3. Statistical summary
        stats_data = []
        feature_names = []
        
        for name, data in data_dict.items():
            if len(data) > 0:
                clean_data = data[~np.isnan(data)]
                if len(clean_data) > 0:
                    stats_data.append([
                        clean_data.mean(),
                        clean_data.std(),
                        clean_data.min(),
                        clean_data.max()
                    ])
                    feature_names.append(name)
        
        if stats_data:
            stats_df = pd.DataFrame(
                stats_data,
                columns=['Mean', 'Std', 'Min', 'Max'],
                index=feature_names
            )
            
            for i, col in enumerate(['Mean', 'Std', 'Min', 'Max']):
                fig.add_trace(
                    go.Bar(
                        x=feature_names,
                        y=stats_df[col],
                        name=col,
                        marker_color=colors[i % len(colors)],
                        offsetgroup=i
                    ),
                    row=2, col=1
                )
        
        # 4. Correlation matrix (if multiple features)
        if len(data_dict) > 1:
            try:
                # Create correlation matrix
                min_length = min(len(data) for data in data_dict.values() if len(data) > 0)
                if min_length > 0:
                    correlation_data = {}
                    for name, data in data_dict.items():
                        clean_data = data[~np.isnan(data)]
                        if len(clean_data) >= min_length:
                            correlation_data[name] = clean_data[:min_length]
                    
                    if len(correlation_data) > 1:
                        corr_df = pd.DataFrame(correlation_data).corr()
                        
                        fig.add_trace(
                            go.Heatmap(
                                z=corr_df.values,
                                x=corr_df.columns,
                                y=corr_df.index,
                                colorscale='RdBu',
                                zmid=0,
                                text=np.round(corr_df.values, 2),
                                texttemplate="%{text}",
                                textfont={"size": 10},
                                showscale=True
                            ),
                            row=2, col=2
                        )
            except:
                pass
        
        fig.update_layout(
            title=title,
            template='plotly_dark',
            height=800
        )
        
        return fig
        
    except Exception as e:
        logger.error(f"Comparison plot creation failed: {e}")
        return None
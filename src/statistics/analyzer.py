"""
Statistical Analysis Module for Advanced Features
================================================

This module integrates statistical analysis functionality to analyze all features
in the advanced_features system, reading data from CSV files and providing
comprehensive statistical analysis with beautiful visualizations.

Adapted from the original statistical_analyzer.py for CSV-based processing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple
import logging
import sys
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from pathlib import Path

# Import our statistical functions
from .statistical_cis import (
    analyze_time_series, fit_t_distribution, fit_gaussian_mixture,
    test_normality, create_beautiful_distribution_plot,
    create_executive_dashboard, create_comparison_plot
)
from .config import get_statistics_config, get_feature_config

class FeatureStatisticalAnalyzer:
    """
    Comprehensive statistical analyzer for all advanced features
    
    Analyzes CSV data files and provides:
    - RPN features (CWT, Kalman, EMA, correlation analysis)
    - Signal features (trading signals, ceiling/bottom detection) 
    - Price features (basic price and market data)
    - Dominance features (market dominance, regime classification)
    - Transfer volume features (exchange flows, transaction data)
    - Advanced features (KAMA, spikes, volatility, technical indicators)
    """
    
    def __init__(self, data_dir: str = "processed_features", 
                 raw_data_dir: str = "data",
                 logger: Optional[logging.Logger] = None):
        self.data_dir = Path(data_dir)
        self.raw_data_dir = Path(raw_data_dir)
        self.logger = logger or logging.getLogger(__name__)
        
        # Load configuration
        self.config = get_statistics_config()
        self.feature_categories = self.config['feature_categories']
        
        # Create output directory
        self.output_dir = Path(self.config['data_source']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Initialized statistical analyzer for {len(self.feature_categories)} feature categories")
        self.logger.info(f"Data directory: {self.data_dir.absolute()}")
        self.logger.info(f"Output directory: {self.output_dir.absolute()}")
    
    def analyze_all_features(self, start_time: Optional[datetime] = None,
                           end_time: Optional[datetime] = None,
                           feature_categories: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Analyze all features across all categories with comprehensive statistics
        
        Args:
            start_time: Start of analysis window (optional for CSV data)
            end_time: End of analysis window (optional for CSV data)
            feature_categories: List of categories to analyze (default: all)
            
        Returns:
            Dictionary with analysis results for each feature category
        """
        if feature_categories is None:
            feature_categories = list(self.feature_categories.keys())
        
        self.logger.info(f"Starting statistical analysis for categories: {feature_categories}")
        
        results = {
            'analysis_timestamp': datetime.now().isoformat(),
            'time_window': {
                'start': start_time.isoformat() if start_time else None,
                'end': end_time.isoformat() if end_time else None
            },
            'categories': {},
            'data_sources': {
                'processed_data_dir': str(self.data_dir),
                'raw_data_dir': str(self.raw_data_dir)
            }
        }
        
        for category in feature_categories:
            if category not in self.feature_categories:
                self.logger.warning(f"Unknown feature category: {category}")
                continue
            
            try:
                self.logger.info(f"Analyzing {category} features...")
                category_results = self._analyze_feature_category(category, start_time, end_time)
                results['categories'][category] = category_results
                
                feature_count = len(category_results.get('features', {}))
                self.logger.info(f"Completed analysis for {category}: {feature_count} features analyzed")
                
            except Exception as e:
                self.logger.error(f"Error analyzing {category} features: {e}")
                results['categories'][category] = {'error': str(e)}
        
        # Generate executive summary
        results['executive_summary'] = self._generate_executive_summary(results)
        
        self.logger.info(f"Statistical analysis complete for {len(results['categories'])} categories")
        return results
    
    def _analyze_feature_category(self, category: str, start_time: Optional[datetime],
                                 end_time: Optional[datetime]) -> Dict[str, Any]:
        """Analyze all features in a specific category"""
        
        category_config = self.feature_categories[category]
        
        # Try to load from processed data first, then raw data
        df = self._load_category_data(category)
        
        if df is None or df.empty:
            return {'error': f'No data available for category {category}'}
        
        # Apply time filtering if specified
        if (start_time or end_time) and 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], errors='coerce')
            if start_time:
                df = df[df['time'] >= start_time]
            if end_time:
                df = df[df['time'] <= end_time]
        
        category_results = {
            'description': category_config['description'],
            'data_source': {
                'file': category_config['file'],
                'records': len(df),
                'time_range': self._get_time_range(df),
                'columns': df.columns.tolist()
            },
            'features': {}
        }
        
        # Analyze each numeric feature in the category
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Get key columns or analyze all numeric columns
        key_columns = category_config.get('key_columns', [])
        analysis_columns = [col for col in numeric_columns 
                          if col not in ['time', 'timestamp'] and 
                          (not key_columns or col in key_columns)]
        
        self.logger.info(f"Analyzing {len(analysis_columns)} columns for {category}: {analysis_columns}")
        
        for feature_name in analysis_columns:
            if feature_name not in df.columns:
                continue
                
            try:
                feature_data = df[feature_name].dropna()
                
                if len(feature_data) < self.config['analysis']['min_data_points']:
                    category_results['features'][feature_name] = {
                        'error': f'Insufficient data points: {len(feature_data)} < {self.config["analysis"]["min_data_points"]}'
                    }
                    continue
                
                # Create time series for analysis
                if 'time' in df.columns:
                    feature_df = df[['time', feature_name]].dropna()
                    feature_df = feature_df.rename(columns={'time': 'time', feature_name: 'value'})
                elif 'timestamp' in df.columns:
                    feature_df = df[['timestamp', feature_name]].dropna()
                    feature_df = feature_df.rename(columns={'timestamp': 'time', feature_name: 'value'})
                else:
                    # Create synthetic time series
                    feature_df = pd.DataFrame({
                        'time': pd.date_range(start='2020-01-01', periods=len(feature_data), freq='h'),
                        'value': feature_data.values
                    })
                
                # Perform comprehensive analysis
                feature_analysis = self._analyze_single_feature(feature_df, feature_name, category)
                category_results['features'][feature_name] = feature_analysis
                
            except Exception as e:
                self.logger.error(f"Error analyzing feature {feature_name}: {e}")
                category_results['features'][feature_name] = {'error': str(e)}
        
        return category_results
    
    def _load_category_data(self, category: str) -> Optional[pd.DataFrame]:
        """Load data for a specific category from CSV files"""
        category_config = self.feature_categories[category]
        filename = category_config['file']
        
        # Try processed data directory first
        processed_file = self.data_dir / filename
        if processed_file.exists():
            try:
                df = pd.read_csv(processed_file)
                self.logger.info(f"Loaded {len(df)} records from processed data: {processed_file}")
                return df
            except Exception as e:
                self.logger.warning(f"Failed to load processed data {processed_file}: {e}")
        
        # Try raw data directory
        raw_file = self.raw_data_dir / filename
        if raw_file.exists():
            try:
                df = pd.read_csv(raw_file)
                self.logger.info(f"Loaded {len(df)} records from raw data: {raw_file}")
                return df
            except Exception as e:
                self.logger.warning(f"Failed to load raw data {raw_file}: {e}")
        
        # Check for alternative filenames
        alternative_names = [
            filename.replace('_features.csv', '.csv'),
            filename.replace('_features_processed.csv', '.csv'),
            filename.replace('.csv', '_processed.csv')
        ]
        
        for alt_name in alternative_names:
            for data_dir in [self.data_dir, self.raw_data_dir]:
                alt_file = data_dir / alt_name
                if alt_file.exists():
                    try:
                        df = pd.read_csv(alt_file)
                        self.logger.info(f"Loaded {len(df)} records from alternative file: {alt_file}")
                        return df
                    except Exception as e:
                        self.logger.warning(f"Failed to load alternative file {alt_file}: {e}")
        
        self.logger.error(f"No data file found for category {category}")
        return None
    
    def _get_time_range(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract time range from DataFrame"""
        time_col = None
        for col in ['time', 'timestamp']:
            if col in df.columns:
                time_col = col
                break
        
        if time_col is None:
            return {'error': 'No time column found'}
        
        try:
            time_series = pd.to_datetime(df[time_col], errors='coerce').dropna()
            if len(time_series) == 0:
                return {'error': 'No valid time data'}
            
            return {
                'start': time_series.min().isoformat(),
                'end': time_series.max().isoformat(),
                'duration_hours': (time_series.max() - time_series.min()).total_seconds() / 3600
            }
        except Exception as e:
            return {'error': f'Time range extraction failed: {str(e)}'}
    
    def _analyze_single_feature(self, df: pd.DataFrame, feature_name: str, category: str) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis on a single feature"""
        
        analysis_results = {
            'basic_stats': self._calculate_basic_statistics(df['value']),
            'distribution_analysis': {},
            'normality_tests': {},
            'time_series_analysis': {},
            'risk_metrics': {},
            'visualization_paths': []
        }
        
        # Use statistical_cis functions
        try:
            # Main time series analysis
            ts_analysis = analyze_time_series(df, time_col='time', value_col='value')
            if ts_analysis and 'error' not in ts_analysis:
                analysis_results['time_series_analysis'] = ts_analysis
            
            # Distribution fitting
            data_values = df['value'].values
            
            t_dist_results = fit_t_distribution(data_values)
            if t_dist_results and 'error' not in t_dist_results:
                analysis_results['distribution_analysis']['t_distribution'] = t_dist_results
            
            gmm_results = fit_gaussian_mixture(data_values)
            if gmm_results and 'error' not in gmm_results:
                analysis_results['distribution_analysis']['gaussian_mixture'] = gmm_results
            
            # Normality tests
            normality_results = test_normality(data_values)
            if normality_results and 'error' not in normality_results:
                analysis_results['normality_tests'] = normality_results
            
        except Exception as e:
            self.logger.warning(f"Could not perform advanced analysis for {feature_name}: {e}")
        
        # Calculate risk metrics
        analysis_results['risk_metrics'] = self._calculate_risk_metrics(df['value'])
        
        # Generate visualizations
        analysis_results['visualization_paths'] = self._create_feature_visualizations(
            df, feature_name, category, analysis_results
        )
        
        return analysis_results
    
    def _calculate_basic_statistics(self, data: pd.Series) -> Dict[str, float]:
        """Calculate basic statistical measures"""
        return {
            'count': len(data),
            'mean': float(data.mean()),
            'std': float(data.std()),
            'min': float(data.min()),
            'max': float(data.max()),
            'median': float(data.median()),
            'q25': float(data.quantile(0.25)),
            'q75': float(data.quantile(0.75)),
            'skewness': float(data.skew()),
            'kurtosis': float(data.kurtosis()),
            'variance': float(data.var()),
            'cv': float(data.std() / data.mean()) if data.mean() != 0 else np.inf
        }
    
    def _calculate_risk_metrics(self, data: pd.Series) -> Dict[str, float]:
        """Calculate financial risk metrics"""
        returns = data.pct_change().dropna()
        
        metrics = {}
        risk_config = self.config['risk_metrics']
        
        if len(returns) > 1:
            # Volatility calculations
            if risk_config['volatility_estimation'] == 'ewm':
                vol_ewm = returns.ewm(span=risk_config['ewm_span']).std().iloc[-1]
                annualized_vol = vol_ewm * np.sqrt(risk_config['annualization_factor'])
            else:
                annualized_vol = returns.std() * np.sqrt(risk_config['annualization_factor'])
            
            metrics.update({
                'volatility': float(annualized_vol),
                'returns_mean': float(returns.mean()),
                'returns_std': float(returns.std()),
                'sharpe_ratio': float(returns.mean() / returns.std() * np.sqrt(risk_config['annualization_factor'])) if returns.std() > 0 else 0,
                'max_drawdown': float((data / data.cummax() - 1).min()),
            })
            
            # VaR calculations
            for confidence_level in risk_config['var_confidence_levels']:
                var_value = returns.quantile(confidence_level)
                es_value = returns[returns <= var_value].mean()
                
                metrics[f'var_{int(confidence_level*100)}'] = float(var_value)
                metrics[f'expected_shortfall_{int(confidence_level*100)}'] = float(es_value)
        
        return metrics
    
    def _create_feature_visualizations(self, df: pd.DataFrame, feature_name: str, 
                                     category: str, analysis_results: Dict) -> List[str]:
        """Create comprehensive visualizations for a feature"""
        
        visualization_paths = []
        viz_config = self.config['visualization']
        
        # Create category output directory
        category_dir = self.output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 1. Time series plot
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=df['time'],
                y=df['value'],
                mode='lines',
                name=feature_name,
                line=dict(color=viz_config['color_palette']['accent'], width=2)
            ))
            
            fig_ts.update_layout(
                title=f'{feature_name.replace("_", " ").title()} Time Series ({category.upper()})',
                xaxis_title='Time',
                yaxis_title='Value',
                template=viz_config['theme'],
                height=viz_config['plot_dimensions']['height']
            )
            
            ts_path = category_dir / f"{feature_name}_timeseries.html"
            fig_ts.write_html(str(ts_path))
            visualization_paths.append(str(ts_path))
            
            # 2. Distribution plot using statistical_cis
            try:
                dist_fig = create_beautiful_distribution_plot(
                    df['value'].values, 
                    title=f'{feature_name.replace("_", " ").title()} Distribution Analysis'
                )
                if dist_fig:
                    dist_path = category_dir / f"{feature_name}_distribution.html"
                    dist_fig.write_html(str(dist_path))
                    visualization_paths.append(str(dist_path))
            except Exception as e:
                self.logger.warning(f"Failed to create distribution plot for {feature_name}: {e}")
            
            # 3. Statistical summary plot
            self._create_summary_plot(analysis_results, feature_name, category_dir, visualization_paths)
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations for {feature_name}: {e}")
        
        return visualization_paths
    
    def _create_summary_plot(self, analysis_results: Dict, feature_name: str, 
                           output_dir: Path, viz_paths: List[str]):
        """Create statistical summary plot"""
        try:
            stats = analysis_results['basic_stats']
            risk_metrics = analysis_results.get('risk_metrics', {})
            
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=['Basic Statistics', 'Risk Metrics']
            )
            
            # Basic statistics
            basic_labels = ['Mean', 'Median', 'Std', 'Skewness', 'Kurtosis']
            basic_values = [
                stats['mean'], stats['median'], stats['std'],
                stats['skewness'], stats['kurtosis']
            ]
            
            fig.add_trace(
                go.Bar(
                    x=basic_labels,
                    y=basic_values,
                    name='Basic Stats',
                    marker_color=self.config['visualization']['color_palette']['primary']
                ),
                row=1, col=1
            )
            
            # Risk metrics
            if risk_metrics:
                risk_labels = list(risk_metrics.keys())[:5]  # Top 5 risk metrics
                risk_values = [risk_metrics[label] for label in risk_labels]
                
                fig.add_trace(
                    go.Bar(
                        x=risk_labels,
                        y=risk_values,
                        name='Risk Metrics',
                        marker_color=self.config['visualization']['color_palette']['danger']
                    ),
                    row=1, col=2
                )
            
            fig.update_layout(
                title=f'{feature_name.replace("_", " ").title()} Statistical Summary',
                template=self.config['visualization']['theme'],
                height=400,
                showlegend=False
            )
            
            summary_path = output_dir / f"{feature_name}_summary.html"
            fig.write_html(str(summary_path))
            viz_paths.append(str(summary_path))
            
        except Exception as e:
            self.logger.error(f"Error creating summary plot: {e}")
    
    def _generate_executive_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate executive summary of all analyses"""
        
        summary = {
            'total_categories': len(results['categories']),
            'total_features': 0,
            'successful_analyses': 0,
            'failed_analyses': 0,
            'key_insights': [],
            'recommendations': []
        }
        
        all_risk_metrics = []
        all_basic_stats = []
        
        for category, category_data in results['categories'].items():
            if 'error' in category_data:
                summary['failed_analyses'] += 1
                continue
            
            features = category_data.get('features', {})
            summary['total_features'] += len(features)
            
            for feature_name, feature_data in features.items():
                if 'error' in feature_data:
                    summary['failed_analyses'] += 1
                else:
                    summary['successful_analyses'] += 1
                    
                    # Collect metrics for summary
                    if 'basic_stats' in feature_data:
                        all_basic_stats.append({
                            'category': category,
                            'feature': feature_name,
                            **feature_data['basic_stats']
                        })
                    
                    if 'risk_metrics' in feature_data:
                        all_risk_metrics.append({
                            'category': category,
                            'feature': feature_name,
                            **feature_data['risk_metrics']
                        })
        
        # Generate insights
        if all_basic_stats:
            # Find most volatile features
            volatile_features = sorted(all_basic_stats, key=lambda x: x.get('cv', 0), reverse=True)[:3]
            summary['key_insights'].append({
                'type': 'highest_volatility',
                'features': [f"{f['category']}.{f['feature']}" for f in volatile_features],
                'values': [f.get('cv', 0) for f in volatile_features]
            })
            
            # Find most skewed features
            skewed_features = sorted(all_basic_stats, key=lambda x: abs(x.get('skewness', 0)), reverse=True)[:3]
            summary['key_insights'].append({
                'type': 'highest_skewness',
                'features': [f"{f['category']}.{f['feature']}" for f in skewed_features],
                'values': [f.get('skewness', 0) for f in skewed_features]
            })
        
        if all_risk_metrics:
            # Find highest risk features
            risky_features = sorted(all_risk_metrics, key=lambda x: x.get('volatility', 0), reverse=True)[:3]
            summary['key_insights'].append({
                'type': 'highest_risk',
                'features': [f"{f['category']}.{f['feature']}" for f in risky_features],
                'values': [f.get('volatility', 0) for f in risky_features]
            })
        
        # Generate recommendations
        summary['recommendations'] = [
            "Monitor high-volatility features for trading signals",
            "Consider risk management for features with high VaR",
            "Investigate non-normal distributions for regime detection",
            "Use correlation analysis for feature selection",
            "Implement dynamic thresholds based on statistical properties"
        ]
        
        return summary
    
    def create_comparison_dashboard(self, results: Dict[str, Any], output_path: str = None) -> str:
        """Create a comprehensive dashboard comparing all features"""
        
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = self.output_dir / f"feature_comparison_dashboard_{timestamp}.html"
        
        # Create comparison dashboard using statistical_cis
        try:
            dashboard_fig = create_executive_dashboard(results)
            if dashboard_fig:
                dashboard_fig.write_html(str(output_path))
                self.logger.info(f"Created comparison dashboard: {output_path}")
                return str(output_path)
        except Exception as e:
            self.logger.warning(f"Could not create executive dashboard: {e}")
        
        # Fallback: create simple comparison dashboard
        self._create_simple_dashboard(results, output_path)
        return str(output_path)
    
    def _create_simple_dashboard(self, results: Dict[str, Any], output_path: str):
        """Create a simple fallback dashboard"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Volatility Comparison', 'Skewness Distribution', 
                          'Risk Metrics', 'Feature Counts'],
        )
        
        # Extract data for plots
        volatility_data = []
        skewness_data = []
        categories = []
        
        for category, category_data in results['categories'].items():
            if 'error' in category_data:
                continue
            
            features = category_data.get('features', {})
            for feature_name, feature_data in features.items():
                if 'error' not in feature_data and 'basic_stats' in feature_data:
                    stats = feature_data['basic_stats']
                    volatility_data.append(stats.get('cv', 0))
                    skewness_data.append(stats.get('skewness', 0))
                    categories.append(f"{category}.{feature_name}")
        
        # Add traces
        if volatility_data:
            # Top 10 most volatile features
            top_10_idx = sorted(range(len(volatility_data)), 
                              key=lambda i: volatility_data[i], reverse=True)[:10]
            
            fig.add_trace(
                go.Bar(
                    x=[categories[i] for i in top_10_idx],
                    y=[volatility_data[i] for i in top_10_idx],
                    name='CV'
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Histogram(x=skewness_data, name='Skewness', nbinsx=20),
                row=1, col=2
            )
        
        # Category counts
        category_counts = {}
        for category, category_data in results['categories'].items():
            if 'error' not in category_data:
                category_counts[category] = len(category_data.get('features', {}))
        
        if category_counts:
            fig.add_trace(
                go.Bar(
                    x=list(category_counts.keys()),
                    y=list(category_counts.values()),
                    name='Feature Count'
                ),
                row=2, col=1
            )
        
        fig.update_layout(
            title='Feature Statistical Analysis Dashboard',
            template=self.config['visualization']['theme'],
            height=self.config['visualization']['plot_dimensions']['dashboard_height']
        )
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
        
        self.logger.info(f"Created simple comparison dashboard: {output_path}")
    
    def export_analysis_results(self, results: Dict[str, Any], format: str = 'json') -> str:
        """Export analysis results to file"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if format == 'json':
            import json
            output_path = self.output_dir / f"feature_analysis_{timestamp}.json"
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        
        elif format == 'csv':
            # Export flattened results as CSV
            output_path = self.output_dir / f"feature_analysis_{timestamp}.csv"
            
            rows = []
            for category, category_data in results['categories'].items():
                if 'error' in category_data:
                    continue
                
                features = category_data.get('features', {})
                for feature_name, feature_data in features.items():
                    if 'error' not in feature_data:
                        row = {
                            'category': category,
                            'feature': feature_name,
                            'description': self.feature_categories[category]['description']
                        }
                        
                        # Add basic stats
                        if 'basic_stats' in feature_data:
                            row.update({f'basic_{k}': v for k, v in feature_data['basic_stats'].items()})
                        
                        # Add risk metrics
                        if 'risk_metrics' in feature_data:
                            row.update({f'risk_{k}': v for k, v in feature_data['risk_metrics'].items()})
                        
                        rows.append(row)
            
            if rows:
                df_export = pd.DataFrame(rows)
                df_export.to_csv(output_path, index=False)
        
        self.logger.info(f"Exported analysis results to: {output_path}")
        return str(output_path)

def run_statistical_analysis(data_dir: str = "processed_features",
                           raw_data_dir: str = "data", 
                           start_time: Optional[datetime] = None,
                           end_time: Optional[datetime] = None,
                           feature_categories: Optional[List[str]] = None,
                           export_format: str = 'json') -> Dict[str, Any]:
    """
    Convenience function to run complete statistical analysis
    
    Args:
        data_dir: Directory containing processed CSV files
        raw_data_dir: Directory containing raw CSV files
        start_time: Start of analysis window
        end_time: End of analysis window
        feature_categories: Categories to analyze
        export_format: Export format ('json' or 'csv')
        
    Returns:
        Analysis results dictionary
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    try:
        analyzer = FeatureStatisticalAnalyzer(data_dir, raw_data_dir, logger)
        
        # Run analysis
        results = analyzer.analyze_all_features(start_time, end_time, feature_categories)
        
        # Export results
        export_path = analyzer.export_analysis_results(results, export_format)
        
        # Create dashboard
        dashboard_path = analyzer.create_comparison_dashboard(results)
        
        logger.info(f"Statistical analysis complete:")
        logger.info(f"- Results exported to: {export_path}")
        logger.info(f"- Dashboard created: {dashboard_path}")
        
        return results
        
    except Exception as e:
        logger.error(f"Statistical analysis failed: {e}")
        raise

if __name__ == "__main__":
    # Example usage with our processed data
    results = run_statistical_analysis()
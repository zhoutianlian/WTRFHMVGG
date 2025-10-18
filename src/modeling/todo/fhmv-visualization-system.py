#!/usr/bin/env python3
"""
FHMV Model Visualization System
================================

A comprehensive visualization framework for FHMV model training, 
diagnostics, and prediction analysis.

Features:
- Real-time training monitoring
- Model convergence analysis
- Regime transition visualization
- Prediction confidence analysis
- Interactive dashboards
- Automated report generation

Author: FHMV Development Team
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings
warnings.filterwarnings('ignore')

# Optional imports for advanced features
try:
    import dash
    from dash import dcc, html, Input, Output
    import dash_bootstrap_components as dbc
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False

class FHMVVisualizationSystem:
    """
    Comprehensive visualization system for FHMV model training and analysis.
    """
    
    def __init__(self, style: str = 'modern', color_scheme: str = 'default'):
        """
        Initialize the visualization system.
        
        Args:
            style: Visualization style ('modern', 'classic', 'publication')
            color_scheme: Color scheme ('default', 'colorblind', 'dark')
        """
        self.style = style
        self.color_scheme = color_scheme
        self.setup_style()
        
        # Define regime colors and names
        self.regime_colors = {
            0: '#2E86AB',  # ST - Stable Trend (Blue)
            1: '#A23B72',  # VT - Volatile Trend (Magenta)
            2: '#F18F01',  # RC - Range Consolidation (Orange)
            3: '#C73E1D',  # RHA - Reversal/High Absorption (Red)
            4: '#6B2D5C',  # HPEM - High Pressure/Extreme Move (Purple)
            5: '#878787'   # AMB - Ambiguous (Gray)
        }
        
        self.regime_names = {
            0: 'Stable Trend (ST)',
            1: 'Volatile Trend (VT)',
            2: 'Range Consolidation (RC)',
            3: 'Reversal/High Absorption (RHA)',
            4: 'High Pressure/Extreme Move (HPEM)',
            5: 'Ambiguous (AMB)'
        }
        
        # Training monitoring data
        self.training_monitor = {
            'log_likelihoods': [],
            'iteration_times': [],
            'parameter_evolution': [],
            'convergence_metrics': []
        }
        
    def setup_style(self):
        """Configure matplotlib and seaborn styles."""
        if self.style == 'modern':
            plt.style.use('seaborn-v0_8-darkgrid')
            sns.set_palette("husl")
        elif self.style == 'classic':
            plt.style.use('classic')
        elif self.style == 'publication':
            plt.style.use('seaborn-v0_8-whitegrid')
            
        # Set color-blind friendly palette if requested
        if self.color_scheme == 'colorblind':
            sns.set_palette("colorblind")
    
    # ==================== TRAINING VISUALIZATION ====================
    
    def create_training_dashboard(self, training_history: List[Dict], 
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comprehensive training dashboard with multiple panels.
        """
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle('FHMV Model Training Dashboard', fontsize=16, fontweight='bold')
        
        # Panel 1: Convergence Plot
        ax1 = fig.add_subplot(gs[0, :2])
        self._plot_convergence(ax1, training_history)
        
        # Panel 2: Parameter Evolution
        ax2 = fig.add_subplot(gs[0, 2:])
        self._plot_parameter_evolution(ax2, training_history)
        
        # Panel 3: Iteration Times
        ax3 = fig.add_subplot(gs[1, 0])
        self._plot_iteration_times(ax3, training_history)
        
        # Panel 4: Quality Metrics
        ax4 = fig.add_subplot(gs[1, 1])
        self._plot_quality_metrics(ax4, training_history)
        
        # Panel 5: Component Analysis
        ax5 = fig.add_subplot(gs[1, 2:])
        self._plot_component_analysis(ax5, training_history)
        
        # Panel 6: Random Start Comparison
        ax6 = fig.add_subplot(gs[2, :2])
        self._plot_random_starts(ax6, training_history)
        
        # Panel 7: Training Summary Table
        ax7 = fig.add_subplot(gs[2, 2:])
        self._create_summary_table(ax7, training_history)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _plot_convergence(self, ax, training_history):
        """Plot log-likelihood convergence over iterations."""
        if not training_history:
            return
            
        # Extract log-likelihoods from all attempts
        for attempt in training_history:
            if 'log_likelihoods' in attempt:
                iterations = range(len(attempt['log_likelihoods']))
                ax.plot(iterations, attempt['log_likelihoods'], 
                       alpha=0.6, label=f"Attempt {attempt.get('attempt_id', '')}")
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Log-Likelihood')
        ax.set_title('EM Algorithm Convergence')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
    
    def _plot_parameter_evolution(self, ax, training_history):
        """Plot evolution of key parameters during training."""
        # This would track specific FHMV parameters
        ax.set_title('Parameter Evolution')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Parameter Value')
        ax.grid(True, alpha=0.3)
    
    def _plot_iteration_times(self, ax, training_history):
        """Plot time per iteration."""
        ax.set_title('Iteration Times')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Time (seconds)')
        ax.grid(True, alpha=0.3)
    
    def _plot_quality_metrics(self, ax, training_history):
        """Plot quality metrics as a radar chart."""
        categories = ['Log-Likelihood', 'Confidence', 'Distribution', 'Convergence']
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax = plt.subplot(projection='polar')
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_title('Quality Metrics')
    
    def _plot_component_analysis(self, ax, training_history):
        """Plot FHMV component analysis (persistence, jump, leverage)."""
        ax.set_title('FHMV Component Analysis')
        ax.set_xlabel('Component')
        ax.set_ylabel('Factor Value')
        ax.grid(True, alpha=0.3)
    
    def _plot_random_starts(self, ax, training_history):
        """Compare multiple random initialization attempts."""
        ax.set_title('Random Start Comparison')
        ax.set_xlabel('Attempt')
        ax.set_ylabel('Final Log-Likelihood')
        ax.grid(True, alpha=0.3)
    
    def _create_summary_table(self, ax, training_history):
        """Create summary statistics table."""
        ax.axis('tight')
        ax.axis('off')
        
        # Create summary data
        summary_data = [
            ['Metric', 'Value'],
            ['Total Iterations', 'N/A'],
            ['Best Log-Likelihood', 'N/A'],
            ['Training Time', 'N/A'],
            ['Convergence Status', 'N/A']
        ]
        
        table = ax.table(cellText=summary_data, loc='center', cellLoc='left')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        ax.set_title('Training Summary', pad=20)
    
    # ==================== PREDICTION VISUALIZATION ====================
    
    def create_prediction_analysis(self, predictions: np.ndarray, 
                                  probabilities: np.ndarray,
                                  features: pd.DataFrame,
                                  true_labels: Optional[np.ndarray] = None,
                                  save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comprehensive prediction analysis visualization.
        """
        fig = plt.figure(figsize=(20, 14))
        gs = GridSpec(4, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle('FHMV Prediction Analysis', fontsize=16, fontweight='bold')
        
        # Panel 1: Regime Sequence
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_regime_sequence(ax1, predictions, true_labels)
        
        # Panel 2: Confidence Heatmap
        ax2 = fig.add_subplot(gs[1, :])
        self._plot_confidence_heatmap(ax2, probabilities)
        
        # Panel 3: Regime Distribution
        ax3 = fig.add_subplot(gs[2, 0])
        self._plot_regime_distribution(ax3, predictions)
        
        # Panel 4: Transition Matrix
        ax4 = fig.add_subplot(gs[2, 1])
        self._plot_transition_matrix(ax4, predictions)
        
        # Panel 5: Confidence Distribution
        ax5 = fig.add_subplot(gs[2, 2])
        self._plot_confidence_distribution(ax5, probabilities)
        
        # Panel 6: Feature Importance
        ax6 = fig.add_subplot(gs[3, :2])
        self._plot_feature_importance(ax6, features, predictions)
        
        # Panel 7: Confusion Matrix (if true labels available)
        if true_labels is not None:
            ax7 = fig.add_subplot(gs[3, 2])
            self._plot_confusion_matrix(ax7, true_labels, predictions)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _plot_regime_sequence(self, ax, predictions, true_labels):
        """Plot predicted regime sequence over time."""
        time_steps = range(len(predictions))
        
        # Plot predictions with colors
        for regime in range(6):
            mask = predictions == regime
            ax.scatter(np.array(time_steps)[mask], predictions[mask],
                      c=self.regime_colors[regime], label=self.regime_names[regime],
                      alpha=0.7, s=20)
        
        if true_labels is not None:
            ax.plot(time_steps, true_labels, 'k--', alpha=0.3, label='True Labels')
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Regime')
        ax.set_title('Regime Sequence Predictions')
        ax.set_yticks(range(6))
        ax.set_yticklabels([f'R{i}' for i in range(6)])
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    def _plot_confidence_heatmap(self, ax, probabilities):
        """Plot confidence heatmap for all predictions."""
        im = ax.imshow(probabilities.T, aspect='auto', cmap='YlOrRd', 
                      interpolation='nearest')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Regime')
        ax.set_title('Prediction Confidence Heatmap')
        ax.set_yticks(range(6))
        ax.set_yticklabels([f'R{i}' for i in range(6)])
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Probability')
    
    def _plot_regime_distribution(self, ax, predictions):
        """Plot distribution of predicted regimes."""
        regime_counts = np.bincount(predictions, minlength=6)
        colors = [self.regime_colors[i] for i in range(6)]
        
        bars = ax.bar(range(6), regime_counts, color=colors, alpha=0.7)
        ax.set_xlabel('Regime')
        ax.set_ylabel('Count')
        ax.set_title('Regime Distribution')
        ax.set_xticks(range(6))
        ax.set_xticklabels([f'R{i}' for i in range(6)])
        
        # Add percentage labels
        total = len(predictions)
        for bar, count in zip(bars, regime_counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count/total:.1%}', ha='center', va='bottom')
    
    def _plot_transition_matrix(self, ax, predictions):
        """Plot regime transition matrix."""
        transition_matrix = np.zeros((6, 6))
        for i in range(len(predictions) - 1):
            transition_matrix[predictions[i], predictions[i+1]] += 1
        
        # Normalize rows
        row_sums = transition_matrix.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(transition_matrix, row_sums, 
                                     where=row_sums > 0)
        
        im = ax.imshow(transition_matrix, cmap='Blues', vmin=0, vmax=1)
        ax.set_xlabel('To Regime')
        ax.set_ylabel('From Regime')
        ax.set_title('Regime Transition Matrix')
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels([f'R{i}' for i in range(6)])
        ax.set_yticklabels([f'R{i}' for i in range(6)])
        
        # Add text annotations
        for i in range(6):
            for j in range(6):
                text = ax.text(j, i, f'{transition_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black" if transition_matrix[i, j] < 0.5 else "white")
        
        plt.colorbar(im, ax=ax, label='Transition Probability')
    
    def _plot_confidence_distribution(self, ax, probabilities):
        """Plot distribution of prediction confidence."""
        max_probs = np.max(probabilities, axis=1)
        
        ax.hist(max_probs, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(np.mean(max_probs), color='red', linestyle='--',
                  label=f'Mean: {np.mean(max_probs):.3f}')
        ax.axvline(np.median(max_probs), color='green', linestyle='--',
                  label=f'Median: {np.median(max_probs):.3f}')
        
        ax.set_xlabel('Maximum Probability')
        ax.set_ylabel('Frequency')
        ax.set_title('Prediction Confidence Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_feature_importance(self, ax, features, predictions):
        """Plot feature importance for regime predictions."""
        # Calculate feature statistics per regime
        feature_names = features.columns[:10]  # First 10 features
        importance_matrix = np.zeros((6, len(feature_names)))
        
        for regime in range(6):
            mask = predictions == regime
            if np.any(mask):
                regime_features = features[mask]
                importance_matrix[regime] = regime_features[feature_names].mean()
        
        im = ax.imshow(importance_matrix, aspect='auto', cmap='RdBu_r')
        ax.set_xlabel('Feature')
        ax.set_ylabel('Regime')
        ax.set_title('Feature Importance by Regime')
        ax.set_xticks(range(len(feature_names)))
        ax.set_xticklabels(feature_names, rotation=45)
        ax.set_yticks(range(6))
        ax.set_yticklabels([f'R{i}' for i in range(6)])
        
        plt.colorbar(im, ax=ax, label='Mean Feature Value')
    
    def _plot_confusion_matrix(self, ax, true_labels, predictions):
        """Plot confusion matrix if true labels available."""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(true_labels, predictions, labels=range(6))
        
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels([f'R{i}' for i in range(6)])
        ax.set_yticklabels([f'R{i}' for i in range(6)])
        
        # Add text annotations
        for i in range(6):
            for j in range(6):
                text = ax.text(j, i, str(cm[i, j]),
                             ha="center", va="center", color="black" if cm[i, j] < cm.max()/2 else "white")
        
        plt.colorbar(im, ax=ax)
    
    # ==================== INTERACTIVE VISUALIZATIONS ====================
    
    def create_interactive_dashboard(self, model_results: Dict) -> go.Figure:
        """
        Create interactive Plotly dashboard for model analysis.
        """
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=('Regime Predictions', 'Confidence Over Time', 'Regime Distribution',
                          'Transition Network', 'Feature Correlations', 'Quality Metrics',
                          'Parameter Evolution', 'Training Progress', 'Model Summary'),
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'bar'}],
                   [{'type': 'scatter'}, {'type': 'heatmap'}, {'type': 'indicator'}],
                   [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'table'}]],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # Add interactive traces here
        # This is a template for the structure
        
        fig.update_layout(
            height=1200,
            showlegend=True,
            title_text="FHMV Interactive Model Dashboard",
            title_font_size=20
        )
        
        return fig
    
    # ==================== REAL-TIME MONITORING ====================
    
    class TrainingMonitor:
        """Real-time training monitor with live updates."""
        
        def __init__(self, update_interval: int = 1):
            self.update_interval = update_interval
            self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
            self.data_buffer = {
                'iterations': [],
                'log_likelihoods': [],
                'times': [],
                'parameters': []
            }
            
        def update(self, iteration: int, log_likelihood: float, 
                  iteration_time: float, parameters: Dict):
            """Update monitor with new training data."""
            self.data_buffer['iterations'].append(iteration)
            self.data_buffer['log_likelihoods'].append(log_likelihood)
            self.data_buffer['times'].append(iteration_time)
            self.data_buffer['parameters'].append(parameters)
            
            # Update plots
            self._update_plots()
            
        def _update_plots(self):
            """Update all monitoring plots."""
            # Clear axes
            for ax in self.axes.flat:
                ax.clear()
            
            # Plot 1: Log-likelihood
            self.axes[0, 0].plot(self.data_buffer['iterations'], 
                               self.data_buffer['log_likelihoods'])
            self.axes[0, 0].set_title('Log-Likelihood Progress')
            self.axes[0, 0].set_xlabel('Iteration')
            self.axes[0, 0].set_ylabel('Log-Likelihood')
            self.axes[0, 0].grid(True)
            
            # Plot 2: Iteration times
            self.axes[0, 1].plot(self.data_buffer['iterations'],
                               self.data_buffer['times'])
            self.axes[0, 1].set_title('Iteration Times')
            self.axes[0, 1].set_xlabel('Iteration')
            self.axes[0, 1].set_ylabel('Time (s)')
            self.axes[0, 1].grid(True)
            
            # Plot 3: Convergence rate
            if len(self.data_buffer['log_likelihoods']) > 1:
                convergence_rate = np.diff(self.data_buffer['log_likelihoods'])
                self.axes[1, 0].plot(self.data_buffer['iterations'][1:],
                                   convergence_rate)
                self.axes[1, 0].set_title('Convergence Rate')
                self.axes[1, 0].set_xlabel('Iteration')
                self.axes[1, 0].set_ylabel('ΔLog-Likelihood')
                self.axes[1, 0].grid(True)
            
            # Plot 4: Current status
            self.axes[1, 1].text(0.5, 0.5, 
                                f"Current Iteration: {self.data_buffer['iterations'][-1]}\n"
                                f"Log-Likelihood: {self.data_buffer['log_likelihoods'][-1]:.4f}\n"
                                f"Last Time: {self.data_buffer['times'][-1]:.2f}s",
                                ha='center', va='center', fontsize=12)
            self.axes[1, 1].set_title('Current Status')
            self.axes[1, 1].axis('off')
            
            plt.tight_layout()
            plt.pause(0.01)
    
    # ==================== REPORT GENERATION ====================
    
    def generate_html_report(self, model_results: Dict, 
                            output_path: str = 'fhmv_report.html'):
        """
        Generate comprehensive HTML report with all visualizations.
        """
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>FHMV Model Report</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 20px;
                    background-color: #f5f5f5;
                }}
                .header {{
                    background-color: #2E86AB;
                    color: white;
                    padding: 20px;
                    text-align: center;
                }}
                .section {{
                    background-color: white;
                    margin: 20px 0;
                    padding: 20px;
                    border-radius: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                .metric {{
                    display: inline-block;
                    margin: 10px;
                    padding: 10px;
                    background-color: #f0f0f0;
                    border-radius: 3px;
                }}
                .chart {{
                    width: 100%;
                    max-width: 800px;
                    margin: 20px auto;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                }}
                th, td {{
                    padding: 8px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #2E86AB;
                    color: white;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>FHMV Model Training Report</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                <div class="metric">
                    <strong>Model Quality:</strong> {model_results.get('quality_grade', 'N/A')}
                </div>
                <div class="metric">
                    <strong>Log-Likelihood:</strong> {model_results.get('log_likelihood', 'N/A'):.4f}
                </div>
                <div class="metric">
                    <strong>Training Time:</strong> {model_results.get('training_time', 'N/A')}s
                </div>
            </div>
            
            <div class="section">
                <h2>Training Performance</h2>
                <!-- Training charts would be embedded here -->
            </div>
            
            <div class="section">
                <h2>Prediction Analysis</h2>
                <!-- Prediction charts would be embedded here -->
            </div>
            
            <div class="section">
                <h2>Model Parameters</h2>
                <table>
                    <tr><th>Parameter</th><th>Value</th></tr>
                    <!-- Parameter table rows -->
                </table>
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
                <ul>
                    <li>Model quality assessment and recommendations</li>
                    <li>Parameter tuning suggestions</li>
                    <li>Data quality observations</li>
                </ul>
            </div>
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Report generated: {output_path}")


# ==================== SPECIALIZED VISUALIZATIONS ====================

class FHMVSpecializedVisualizations:
    """Additional specialized visualizations for FHMV model analysis."""
    
    @staticmethod
    def plot_factor_decomposition(fhmv_params: Dict, save_path: Optional[str] = None):
        """
        Visualize FHMV factor decomposition (Persistence, Jump, Leverage).
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('FHMV Factor Decomposition Analysis', fontsize=14, fontweight='bold')
        
        # Plot persistence chains
        ax = axes[0, 0]
        if 'p_persistence' in fhmv_params:
            chains = range(len(fhmv_params['p_persistence']))
            ax.bar(chains, fhmv_params['p_persistence'], color='steelblue', alpha=0.7)
            ax.set_title('Persistence Chain Probabilities')
            ax.set_xlabel('Chain Index')
            ax.set_ylabel('Probability')
            ax.set_ylim([0, 1])
        
        # Plot jump parameters
        ax = axes[0, 1]
        if 'q_jump' in fhmv_params:
            jump_params = ['q_jump', 'q_jump_revert']
            values = [fhmv_params.get('q_jump', 0), fhmv_params.get('q_jump_revert', 0)]
            ax.bar(jump_params, values, color='coral', alpha=0.7)
            ax.set_title('Jump State Transition Probabilities')
            ax.set_ylabel('Probability')
            ax.set_ylim([0, 1])
        
        # Plot magnitude parameters
        ax = axes[1, 0]
        magnitude_params = ['c1_persistence', 'm1_jump', 'l1_leverage', 'sigma_sq_overall']
        magnitude_values = [
            fhmv_params.get('c1_persistence', 0),
            fhmv_params.get('m1_jump', 0),
            fhmv_params.get('l1_leverage', 0),
            fhmv_params.get('sigma_sq_overall', 0)
        ]
        ax.bar(magnitude_params, magnitude_values, color='lightgreen', alpha=0.7)
        ax.set_title('Magnitude Parameters')
        ax.set_xlabel('Parameter')
        ax.set_ylabel('Value')
        ax.tick_params(axis='x', rotation=45)
        
        # Plot theta parameters
        ax = axes[1, 1]
        theta_params = ['theta_c', 'theta_m', 'theta_l']
        theta_values = [
            fhmv_params.get('theta_c_persistence', 0),
            fhmv_params.get('theta_m_jump', 0),
            fhmv_params.get('theta_l_leverage', 0)
        ]
        ax.bar(theta_params, theta_values, color='mediumpurple', alpha=0.7)
        ax.set_title('Theta (Scaling) Parameters')
        ax.set_xlabel('Parameter')
        ax.set_ylabel('Value')
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_stmm_components(stmm_params: List, regime_idx: int = 0, 
                            save_path: Optional[str] = None):
        """
        Visualize Student's t-Mixture Model components for a specific regime.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'StMM Components for Regime {regime_idx}', fontsize=14, fontweight='bold')
        
        if regime_idx < len(stmm_params):
            regime_params = stmm_params[regime_idx]
            
            # Plot mixture weights
            ax = axes[0, 0]
            weights = [comp['weight'] for comp in regime_params]
            ax.pie(weights, labels=[f'Comp {i}' for i in range(len(weights))],
                  autopct='%1.1f%%', startangle=90)
            ax.set_title('Mixture Component Weights')
            
            # Plot degrees of freedom
            ax = axes[0, 1]
            dofs = [comp['dof'] for comp in regime_params]
            ax.bar(range(len(dofs)), dofs, color='orange', alpha=0.7)
            ax.set_title('Degrees of Freedom')
            ax.set_xlabel('Component')
            ax.set_ylabel('DoF')
            
            # Plot mean vectors (first 2 dimensions)
            ax = axes[1, 0]
            for i, comp in enumerate(regime_params):
                mean = comp['mean'][:2]  # First 2 dimensions
                ax.scatter(mean[0], mean[1], s=100, label=f'Comp {i}')
            ax.set_title('Mean Vectors (2D Projection)')
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot covariance trace
            ax = axes[1, 1]
            cov_traces = [np.trace(comp['covariance']) for comp in regime_params]
            ax.bar(range(len(cov_traces)), cov_traces, color='green', alpha=0.7)
            ax.set_title('Covariance Matrix Trace')
            ax.set_xlabel('Component')
            ax.set_ylabel('Trace(Σ)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def create_3d_regime_trajectory(predictions: np.ndarray, features: pd.DataFrame,
                                   feature_indices: List[int] = [0, 1, 2]):
        """
        Create 3D trajectory visualization of regime evolution.
        """
        fig = go.Figure()
        
        # Add traces for each regime
        for regime in range(6):
            mask = predictions == regime
            if np.any(mask):
                fig.add_trace(go.Scatter3d(
                    x=features.iloc[mask, feature_indices[0]],
                    y=features.iloc[mask, feature_indices[1]],
                    z=features.iloc[mask, feature_indices[2]],
                    mode='markers',
                    marker=dict(size=4, opacity=0.7),
                    name=f'Regime {regime}'
                ))
        
        fig.update_layout(
            title='3D Regime Trajectory',
            scene=dict(
                xaxis_title=f'Feature {feature_indices[0]}',
                yaxis_title=f'Feature {feature_indices[1]}',
                zaxis_title=f'Feature {feature_indices[2]}'
            ),
            height=600
        )
        
        return fig


# ==================== INTEGRATION HELPER ====================

class FHMVVisualizationIntegrator:
    """
    Helper class to integrate visualization system with existing FHMV trainer.
    """
    
    def __init__(self, trainer):
        """
        Initialize integrator with FHMV trainer instance.
        
        Args:
            trainer: FHMVUnifiedTrainer instance
        """
        self.trainer = trainer
        self.viz_system = FHMVVisualizationSystem()
        self.specialized_viz = FHMVSpecializedVisualizations()
        
    def visualize_training(self, save_dir: str = 'visualizations'):
        """Create all training visualizations."""
        os.makedirs(save_dir, exist_ok=True)
        
        # Training dashboard
        if self.trainer.training_history:
            fig = self.viz_system.create_training_dashboard(
                self.trainer.training_history,
                save_path=f"{save_dir}/training_dashboard.png"
            )
            plt.show()
        
        # Factor decomposition
        if self.trainer.model and hasattr(self.trainer.model, 'fhmv_params_'):
            fig = self.specialized_viz.plot_factor_decomposition(
                self.trainer.model.fhmv_params_,
                save_path=f"{save_dir}/factor_decomposition.png"
            )
            plt.show()
    
    def visualize_predictions(self, test_data: pd.DataFrame, 
                            save_dir: str = 'visualizations'):
        """Create all prediction visualizations."""
        os.makedirs(save_dir, exist_ok=True)
        
        # Get predictions
        predictions, probabilities = self.trainer.predict(test_data, return_probabilities=True)
        
        # Prediction analysis
        true_labels = test_data['regime'].values if 'regime' in test_data else None
        fig = self.viz_system.create_prediction_analysis(
            predictions, probabilities, test_data,
            true_labels=true_labels,
            save_path=f"{save_dir}/prediction_analysis.png"
        )
        plt.show()
        
        # 3D trajectory
        if test_data.shape[1] >= 3:
            fig_3d = self.specialized_viz.create_3d_regime_trajectory(
                predictions, test_data[self.trainer.feature_names]
            )
            fig_3d.write_html(f"{save_dir}/3d_trajectory.html")
    
    def generate_full_report(self, test_data: Optional[pd.DataFrame] = None,
                           output_path: str = 'fhmv_full_report.html'):
        """Generate comprehensive HTML report with all visualizations."""
        
        # Collect all results
        model_results = {
            'training_history': self.trainer.training_history,
            'best_log_likelihood': self.trainer.best_log_likelihood,
            'model_config': self.trainer.config
        }
        
        if test_data is not None:
            eval_results = self.trainer.evaluate_model(test_data)
            model_results.update(eval_results)
        
        # Generate report
        self.viz_system.generate_html_report(model_results, output_path)
        
        print(f"📊 Full report generated: {output_path}")


# ==================== USAGE EXAMPLE ====================

def example_usage():
    """
    Example of how to use the visualization system with FHMV trainer.
    """
    # This would be imported from your existing code
    # from fhmv_unified_trainer import FHMVUnifiedTrainer
    
    # # Initialize trainer
    # trainer = FHMVUnifiedTrainer()
    
    # # Generate and train
    # data = trainer.generate_synthetic_data(1000)
    # results = trainer.train_model(data)
    
    # # Initialize visualization integrator
    # viz_integrator = FHMVVisualizationIntegrator(trainer)
    
    # # Create visualizations
    # viz_integrator.visualize_training()
    
    # # Test data visualization
    # test_data = trainer.generate_synthetic_data(200)
    # viz_integrator.visualize_predictions(test_data)
    
    # # Generate full report
    # viz_integrator.generate_full_report(test_data)
    
    print("Visualization system ready for integration!")


if __name__ == "__main__":
    example_usage()

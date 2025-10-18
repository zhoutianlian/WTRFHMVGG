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

import os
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
        try:
            if self.style == 'modern':
                plt.style.use('seaborn-v0_8-darkgrid')
                sns.set_palette("husl")
            elif self.style == 'classic':
                plt.style.use('classic')
            elif self.style == 'publication':
                plt.style.use('seaborn-v0_8-whitegrid')
        except OSError:
            # Fallback if seaborn styles are not available
            plt.style.use('default')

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
            ax.text(0.5, 0.5, 'No training history available',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('EM Algorithm Convergence')
            return

        # Extract log-likelihoods from all attempts
        plotted_any = False
        for i, session in enumerate(training_history):
            if 'results' in session and 'training_attempts' in session['results']:
                attempts = session['results']['training_attempts']
                for j, attempt in enumerate(attempts):
                    if 'model' in attempt and hasattr(attempt['model'], 'log_likelihood_history_'):
                        log_lls = attempt['model'].log_likelihood_history_
                        iterations = range(len(log_lls))
                        ax.plot(iterations, log_lls,
                               alpha=0.6, label=f"Session {i+1}, Attempt {j+1}")
                        plotted_any = True

        if not plotted_any:
            # Fallback: plot from results if available
            for i, session in enumerate(training_history):
                if 'results' in session and 'training_attempts' in session['results']:
                    attempts = session['results']['training_attempts']
                    likelihoods = [a.get('likelihood', 0) for a in attempts]
                    if likelihoods:
                        ax.bar(range(len(likelihoods)), likelihoods, alpha=0.6,
                              label=f"Session {i+1} Final Likelihoods")
                        plotted_any = True

        if plotted_any:
            ax.legend(loc='best')
        else:
            ax.text(0.5, 0.5, 'No convergence data available',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Log-Likelihood')
        ax.set_title('EM Algorithm Convergence')
        ax.grid(True, alpha=0.3)

    def _plot_parameter_evolution(self, ax, training_history):
        """Plot evolution of key parameters during training."""
        if not training_history:
            ax.text(0.5, 0.5, 'No parameter evolution data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Parameter Evolution')
            return

        # Extract parameter evolution if available
        plotted_any = False
        for i, session in enumerate(training_history):
            if 'results' in session and 'training_attempts' in session['results']:
                attempts = session['results']['training_attempts']
                for j, attempt in enumerate(attempts):
                    if 'parameter_history' in attempt:
                        param_hist = attempt['parameter_history']
                        iterations = range(len(param_hist))

                        # Plot key FHMV parameters
                        for param_name in ['c1_persistence', 'm1_jump', 'sigma_sq_overall']:
                            if param_name in param_hist[0]:
                                values = [p[param_name] for p in param_hist]
                                ax.plot(iterations, values,
                                       label=f"{param_name} (S{i+1}A{j+1})", alpha=0.7)
                                plotted_any = True

        if plotted_any:
            ax.legend(loc='best')
        else:
            ax.text(0.5, 0.5, 'No parameter evolution tracking',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Parameter Evolution')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Parameter Value')
        ax.grid(True, alpha=0.3)

    def _plot_iteration_times(self, ax, training_history):
        """Plot time per iteration."""
        if not training_history:
            ax.text(0.5, 0.5, 'No timing data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Iteration Times')
            return

        times = []
        labels = []

        for i, session in enumerate(training_history):
            if 'results' in session and 'training_attempts' in session['results']:
                attempts = session['results']['training_attempts']
                for j, attempt in enumerate(attempts):
                    if 'training_time' in attempt:
                        times.append(attempt['training_time'])
                        labels.append(f"S{i+1}A{j+1}")

        if times:
            ax.bar(range(len(times)), times, alpha=0.7, color='skyblue')
            ax.set_xticks(range(len(times)))
            ax.set_xticklabels(labels, rotation=45)
        else:
            ax.text(0.5, 0.5, 'No timing data available',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Training Times per Attempt')
        ax.set_xlabel('Training Attempt')
        ax.set_ylabel('Time (seconds)')
        ax.grid(True, alpha=0.3)

    def _plot_quality_metrics(self, ax, training_history):
        """Plot quality metrics as a radar chart."""
        if not training_history:
            ax.text(0.5, 0.5, 'No quality data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Quality Metrics')
            return

        # Get latest quality assessment
        latest_session = training_history[-1] if training_history else None
        if latest_session and 'results' in latest_session and 'quality_assessment' in latest_session['results']:
            qa = latest_session['results']['quality_assessment']

            categories = ['Log-Likelihood', 'Confidence', 'Distribution', 'Overall']
            values = [
                qa.get('log_likelihood_score', 0) / 40 * 100,  # Normalize to 0-100
                qa.get('confidence_score', 0) / 30 * 100,
                qa.get('distribution_score', 0) / 20 * 100,
                qa.get('score', 0)
            ]

            # Create simple bar chart instead of radar for better compatibility
            bars = ax.bar(categories, values, alpha=0.7, color=['blue', 'green', 'orange', 'red'])
            ax.set_ylim(0, 100)
            ax.set_ylabel('Score (%)')

            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.1f}', ha='center', va='bottom')
        else:
            ax.text(0.5, 0.5, 'No quality assessment data',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Quality Metrics')
        ax.tick_params(axis='x', rotation=45)

    def _plot_component_analysis(self, ax, training_history):
        """Plot FHMV component analysis (persistence, jump, leverage)."""
        if not training_history:
            ax.text(0.5, 0.5, 'No component data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('FHMV Component Analysis')
            return

        # Extract FHMV parameters from latest trained model
        latest_session = training_history[-1] if training_history else None
        if (latest_session and 'results' in latest_session and
            'training_attempts' in latest_session['results']):

            best_attempt = None
            best_likelihood = -np.inf

            for attempt in latest_session['results']['training_attempts']:
                if attempt.get('likelihood', -np.inf) > best_likelihood:
                    best_likelihood = attempt['likelihood']
                    best_attempt = attempt

            if best_attempt and 'model' in best_attempt:
                model = best_attempt['model']

                # Try to extract FHMV parameters
                if hasattr(model, 'fhmv_params_') and model.fhmv_params_:
                    params = model.fhmv_params_

                    components = []
                    values = []

                    if 'c1_persistence' in params:
                        components.append('Persistence\n(c1)')
                        values.append(params['c1_persistence'])
                    if 'm1_jump' in params:
                        components.append('Jump\n(m1)')
                        values.append(params['m1_jump'])
                    if 'l1_leverage' in params:
                        components.append('Leverage\n(l1)')
                        values.append(params['l1_leverage'])
                    if 'sigma_sq_overall' in params:
                        components.append('Overall\nVariance')
                        values.append(params['sigma_sq_overall'])

                    if components and values:
                        ax.bar(components, values, alpha=0.7,
                              color=['steelblue', 'coral', 'lightgreen', 'mediumpurple'])
                    else:
                        ax.text(0.5, 0.5, 'No FHMV parameters available',
                               ha='center', va='center', transform=ax.transAxes)
                else:
                    ax.text(0.5, 0.5, 'Model has no FHMV parameters',
                           ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'No successful training attempts',
                       ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, 'No training data available',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('FHMV Component Analysis')
        ax.set_ylabel('Factor Value')
        ax.grid(True, alpha=0.3)

    def _plot_random_starts(self, ax, training_history):
        """Compare multiple random initialization attempts."""
        if not training_history:
            ax.text(0.5, 0.5, 'No training attempts data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Random Start Comparison')
            return

        attempt_nums = []
        likelihoods = []

        for i, session in enumerate(training_history):
            if 'results' in session and 'training_attempts' in session['results']:
                attempts = session['results']['training_attempts']
                for j, attempt in enumerate(attempts):
                    likelihood = attempt.get('likelihood', -np.inf)
                    if not np.isinf(likelihood):
                        attempt_nums.append(f"S{i+1}A{j+1}")
                        likelihoods.append(likelihood)

        if attempt_nums and likelihoods:
            bars = ax.bar(range(len(likelihoods)), likelihoods, alpha=0.7)
            ax.set_xticks(range(len(attempt_nums)))
            ax.set_xticklabels(attempt_nums, rotation=45)

            # Highlight best attempt
            best_idx = np.argmax(likelihoods)
            bars[best_idx].set_color('gold')
            bars[best_idx].set_alpha(1.0)

            ax.axhline(max(likelihoods), color='red', linestyle='--', alpha=0.7,
                      label=f'Best: {max(likelihoods):.3f}')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No successful attempts to compare',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Random Start Comparison')
        ax.set_xlabel('Attempt')
        ax.set_ylabel('Final Log-Likelihood')
        ax.grid(True, alpha=0.3)

    def _create_summary_table(self, ax, training_history):
        """Create summary statistics table."""
        ax.axis('tight')
        ax.axis('off')

        if not training_history:
            ax.text(0.5, 0.5, 'No training history for summary',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Training Summary')
            return

        latest_session = training_history[-1]

        # Create summary data
        summary_data = [['Metric', 'Value']]

        if 'results' in latest_session:
            results = latest_session['results']

            # Total iterations (sum across all attempts)
            total_iters = 'N/A'
            if 'training_attempts' in results:
                total_iters = len(results['training_attempts'])

            # Best log-likelihood
            best_ll = 'N/A'
            if 'best_likelihood' in results:
                best_ll = f"{results['best_likelihood']:.4f}"

            # Training time
            total_time = 'N/A'
            if 'training_attempts' in results:
                times = [a.get('training_time', 0) for a in results['training_attempts']]
                total_time = f"{sum(times):.1f}s"

            # Convergence status
            convergence = 'N/A'
            if 'quality_assessment' in results:
                grade = results['quality_assessment'].get('grade', 'Unknown')
                convergence = grade

            summary_data.extend([
                ['Total Attempts', str(total_iters)],
                ['Best Log-Likelihood', str(best_ll)],
                ['Training Time', str(total_time)],
                ['Quality Grade', str(convergence)]
            ])
        else:
            summary_data.extend([
                ['Total Iterations', 'N/A'],
                ['Best Log-Likelihood', 'N/A'],
                ['Training Time', 'N/A'],
                ['Convergence Status', 'N/A']
            ])

        table = ax.table(cellText=summary_data, loc='center', cellLoc='left')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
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
            if np.any(mask):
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
                             ha="center", va="center",
                             color="black" if transition_matrix[i, j] < 0.5 else "white")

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
        try:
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
                                 ha="center", va="center",
                                 color="black" if cm[i, j] < cm.max()/2 else "white")

            plt.colorbar(im, ax=ax)

        except ImportError:
            ax.text(0.5, 0.5, 'sklearn not available for confusion matrix',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Confusion Matrix (sklearn required)')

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

        # Add interactive traces here based on model_results
        # This is a template that would be filled with actual data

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
            self.fig.suptitle('FHMV Real-Time Training Monitor', fontsize=14, fontweight='bold')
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

            if not self.data_buffer['iterations']:
                return

            # Plot 1: Log-likelihood
            self.axes[0, 0].plot(self.data_buffer['iterations'],
                               self.data_buffer['log_likelihoods'], 'b-', linewidth=2)
            self.axes[0, 0].set_title('Log-Likelihood Progress')
            self.axes[0, 0].set_xlabel('Iteration')
            self.axes[0, 0].set_ylabel('Log-Likelihood')
            self.axes[0, 0].grid(True, alpha=0.3)

            # Plot 2: Iteration times
            self.axes[0, 1].plot(self.data_buffer['iterations'],
                               self.data_buffer['times'], 'g-', linewidth=2)
            self.axes[0, 1].set_title('Iteration Times')
            self.axes[0, 1].set_xlabel('Iteration')
            self.axes[0, 1].set_ylabel('Time (s)')
            self.axes[0, 1].grid(True, alpha=0.3)

            # Plot 3: Convergence rate
            if len(self.data_buffer['log_likelihoods']) > 1:
                convergence_rate = np.diff(self.data_buffer['log_likelihoods'])
                self.axes[1, 0].plot(self.data_buffer['iterations'][1:],
                                   convergence_rate, 'r-', linewidth=2)
                self.axes[1, 0].axhline(0, color='k', linestyle='--', alpha=0.5)
                self.axes[1, 0].set_title('Convergence Rate')
                self.axes[1, 0].set_xlabel('Iteration')
                self.axes[1, 0].set_ylabel('ΔLog-Likelihood')
                self.axes[1, 0].grid(True, alpha=0.3)

            # Plot 4: Current status and parameter values
            self.axes[1, 1].axis('off')

            current_iter = self.data_buffer['iterations'][-1]
            current_ll = self.data_buffer['log_likelihoods'][-1]
            current_time = self.data_buffer['times'][-1]

            status_text = f"Current Iteration: {current_iter}\n"
            status_text += f"Log-Likelihood: {current_ll:.4f}\n"
            status_text += f"Last Time: {current_time:.2f}s\n\n"

            # Add current parameter values if available
            if self.data_buffer['parameters']:
                current_params = self.data_buffer['parameters'][-1]
                status_text += "Current Parameters:\n"
                for key, value in current_params.items():
                    if isinstance(value, (int, float)):
                        status_text += f"{key}: {value:.4f}\n"

            self.axes[1, 1].text(0.05, 0.95, status_text, transform=self.axes[1, 1].transAxes,
                                fontsize=10, verticalalignment='top', fontfamily='monospace',
                                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            self.axes[1, 1].set_title('Current Status')

            plt.tight_layout()
            plt.pause(0.01)

    # ==================== REPORT GENERATION ====================

    def generate_html_report(self, model_results: Dict,
                            output_path: str = 'fhmv_report.html'):
        """
        Generate comprehensive HTML report with all visualizations.
        """
        # Extract key metrics for the report
        quality_grade = model_results.get('quality_assessment', {}).get('grade', 'N/A')
        log_likelihood = model_results.get('train_likelihood', 'N/A')
        if isinstance(log_likelihood, float):
            log_likelihood = f"{log_likelihood:.4f}"

        training_time = 'N/A'
        if 'training_attempts' in model_results:
            times = [a.get('training_time', 0) for a in model_results['training_attempts']]
            training_time = f"{sum(times):.1f}"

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
                    border-radius: 5px;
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
                    padding: 15px;
                    background-color: #f0f8ff;
                    border-radius: 5px;
                    border-left: 4px solid #2E86AB;
                }}
                .metric-label {{
                    font-weight: bold;
                    color: #2E86AB;
                }}
                .metric-value {{
                    font-size: 1.2em;
                    color: #333;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 10px 0;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #2E86AB;
                    color: white;
                }}
                .recommendation {{
                    background-color: #e8f5e8;
                    padding: 10px;
                    border-left: 4px solid #4CAF50;
                    margin: 10px 0;
                }}
                .warning {{
                    background-color: #fff3cd;
                    padding: 10px;
                    border-left: 4px solid #ffc107;
                    margin: 10px 0;
                }}
                .error {{
                    background-color: #f8d7da;
                    padding: 10px;
                    border-left: 4px solid #dc3545;
                    margin: 10px 0;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🎯 FHMV Model Training Report</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>

            <div class="section">
                <h2>📊 Executive Summary</h2>
                <div class="metric">
                    <div class="metric-label">Model Quality:</div>
                    <div class="metric-value">{quality_grade}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Log-Likelihood:</div>
                    <div class="metric-value">{log_likelihood}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Training Time:</div>
                    <div class="metric-value">{training_time}s</div>
                </div>
            </div>

            <div class="section">
                <h2>🔍 Model Performance Details</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th><th>Description</th></tr>
        """

        # Add detailed metrics table
        if 'quality_assessment' in model_results:
            qa = model_results['quality_assessment']
            html_content += f"""
                    <tr><td>Overall Score</td><td>{qa.get('score', 'N/A'):.1f}/100</td><td>Composite quality score</td></tr>
                    <tr><td>Log-Likelihood Score</td><td>{qa.get('log_likelihood_score', 'N/A'):.1f}/40</td><td>Model fit quality</td></tr>
                    <tr><td>Confidence Score</td><td>{qa.get('confidence_score', 'N/A'):.1f}/30</td><td>Prediction reliability</td></tr>
                    <tr><td>Distribution Score</td><td>{qa.get('distribution_score', 'N/A'):.1f}/20</td><td>Regime balance</td></tr>
            """

        if 'prediction_confidence' in model_results:
            conf = model_results['prediction_confidence']
            html_content += f"""
                    <tr><td>Mean Confidence</td><td>{conf.get('mean', 'N/A'):.3f}</td><td>Average prediction confidence</td></tr>
                    <tr><td>Confidence Std</td><td>{conf.get('std', 'N/A'):.3f}</td><td>Confidence variability</td></tr>
            """

        html_content += """
                </table>
            </div>

            <div class="section">
                <h2>🎭 Regime Analysis</h2>
        """

        if 'regime_distribution' in model_results:
            regime_dist = model_results['regime_distribution']
            total_samples = np.sum(regime_dist)
            regime_names = ['Stable Trend', 'Volatile Trend', 'Range Consolidation',
                           'Reversal/High Absorption', 'High Pressure/Extreme Move', 'Ambiguous']

            html_content += "<table><tr><th>Regime</th><th>Count</th><th>Percentage</th></tr>"
            for i, count in enumerate(regime_dist):
                percentage = (count / total_samples * 100) if total_samples > 0 else 0
                regime_name = regime_names[i] if i < len(regime_names) else f'Regime {i}'
                html_content += f"<tr><td>{regime_name}</td><td>{count}</td><td>{percentage:.1f}%</td></tr>"
            html_content += "</table>"

        html_content += """
            </div>

            <div class="section">
                <h2>💡 Recommendations</h2>
        """

        # Add recommendations based on quality
        if 'quality_assessment' in model_results:
            score = model_results['quality_assessment']['score']
            if score >= 90:
                html_content += """
                <div class="recommendation">
                    ✅ <strong>Excellent Quality:</strong> Model is ready for production deployment!
                    <ul>
                        <li>High confidence in regime predictions</li>
                        <li>Well-balanced regime distribution</li>
                        <li>Strong model convergence</li>
                    </ul>
                </div>
                """
            elif score >= 75:
                html_content += """
                <div class="recommendation">
                    ✅ <strong>Good Quality:</strong> Model is suitable for most applications.
                    <ul>
                        <li>Consider additional validation on out-of-sample data</li>
                        <li>Monitor performance in production</li>
                    </ul>
                </div>
                """
            elif score >= 60:
                html_content += """
                <div class="warning">
                    ⚠️ <strong>Acceptable Quality:</strong> Consider improvements:
                    <ul>
                        <li>Increase number of training iterations</li>
                        <li>Try more random initializations</li>
                        <li>Review data quality and preprocessing</li>
                    </ul>
                </div>
                """
            else:
                html_content += """
                <div class="error">
                    ❌ <strong>Poor Quality:</strong> Significant improvements needed:
                    <ul>
                        <li>Check data quality and feature engineering</li>
                        <li>Increase model complexity or adjust parameters</li>
                        <li>Consider different initialization strategies</li>
                        <li>Validate data preprocessing steps</li>
                    </ul>
                </div>
                """

        html_content += """
            </div>

            <div class="section">
                <h2>📈 Training History</h2>
        """

        if 'training_attempts' in model_results:
            attempts = model_results['training_attempts']
            html_content += f"<p><strong>Total Training Attempts:</strong> {len(attempts)}</p>"
            successful_attempts = [a for a in attempts if not np.isinf(a.get('likelihood', -np.inf))]
            html_content += f"<p><strong>Successful Attempts:</strong> {len(successful_attempts)}</p>"

            if successful_attempts:
                likelihoods = [a['likelihood'] for a in successful_attempts]
                html_content += f"<p><strong>Best Log-Likelihood:</strong> {max(likelihoods):.4f}</p>"
                html_content += f"<p><strong>Average Log-Likelihood:</strong> {np.mean(likelihoods):.4f}</p>"

        html_content += """
            </div>

            <div class="section">
                <h2>ℹ️ Technical Details</h2>
                <p><strong>Model Type:</strong> Factor-based Hidden Markov Model Variant (FHMV)</p>
                <p><strong>Emission Model:</strong> Student's t-Mixture Model (StMM)</p>
                <p><strong>Optimization Algorithm:</strong> Expectation-Maximization (EM)</p>
                <p><strong>Report Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </body>
        </html>
        """

        with open(output_path, 'w') as f:
            f.write(html_content)

        print(f"📊 HTML report generated: {output_path}")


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
        else:
            ax.text(0.5, 0.5, 'No persistence data available',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Persistence Chain Probabilities')

        # Plot jump parameters
        ax = axes[0, 1]
        if 'q_jump' in fhmv_params:
            jump_params = ['q_jump', 'q_jump_revert']
            values = [fhmv_params.get('q_jump', 0), fhmv_params.get('q_jump_revert', 0)]
            ax.bar(jump_params, values, color='coral', alpha=0.7)
            ax.set_title('Jump State Transition Probabilities')
            ax.set_ylabel('Probability')
            ax.set_ylim([0, 1])
        else:
            ax.text(0.5, 0.5, 'No jump data available',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Jump State Transition Probabilities')

        # Plot magnitude parameters
        ax = axes[1, 0]
        magnitude_params = ['c1_persistence', 'm1_jump', 'l1_leverage', 'sigma_sq_overall']
        magnitude_values = [
            fhmv_params.get('c1_persistence', 0),
            fhmv_params.get('m1_jump', 0),
            fhmv_params.get('l1_leverage', 0),
            fhmv_params.get('sigma_sq_overall', 0)
        ]

        if any(magnitude_values):
            ax.bar(magnitude_params, magnitude_values, color='lightgreen', alpha=0.7)
            ax.tick_params(axis='x', rotation=45)
        else:
            ax.text(0.5, 0.5, 'No magnitude data available',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Magnitude Parameters')
        ax.set_xlabel('Parameter')
        ax.set_ylabel('Value')

        # Plot theta parameters
        ax = axes[1, 1]
        theta_params = ['theta_c', 'theta_m', 'theta_l']
        theta_values = [
            fhmv_params.get('theta_c_persistence', 0),
            fhmv_params.get('theta_m_jump', 0),
            fhmv_params.get('theta_l_leverage', 0)
        ]

        if any(theta_values):
            ax.bar(theta_params, theta_values, color='mediumpurple', alpha=0.7)
            ax.set_ylim([0, 1])
        else:
            ax.text(0.5, 0.5, 'No theta data available',
                   ha='center', va='center', transform=ax.transAxes)

        ax.set_title('Theta (Scaling) Parameters')
        ax.set_xlabel('Parameter')
        ax.set_ylabel('Value')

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

        if regime_idx < len(stmm_params) and stmm_params[regime_idx]:
            regime_params = stmm_params[regime_idx]

            # Plot mixture weights
            ax = axes[0, 0]
            if regime_params and len(regime_params) > 0:
                weights = [comp.get('weight', 0) for comp in regime_params]
                if weights:
                    ax.pie(weights, labels=[f'Comp {i}' for i in range(len(weights))],
                          autopct='%1.1f%%', startangle=90)
                    ax.set_title('Mixture Component Weights')
                else:
                    ax.text(0.5, 0.5, 'No weight data', ha='center', va='center')
            else:
                ax.text(0.5, 0.5, 'No component data', ha='center', va='center')

            # Plot degrees of freedom
            ax = axes[0, 1]
            if regime_params and len(regime_params) > 0:
                dofs = [comp.get('dof', 0) for comp in regime_params]
                if dofs:
                    ax.bar(range(len(dofs)), dofs, color='orange', alpha=0.7)
                    ax.set_title('Degrees of Freedom')
                    ax.set_xlabel('Component')
                    ax.set_ylabel('DoF')
                else:
                    ax.text(0.5, 0.5, 'No DoF data', ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'No component data', ha='center', va='center', transform=ax.transAxes)

            # Plot mean vectors (first 2 dimensions)
            ax = axes[1, 0]
            if regime_params and len(regime_params) > 0:
                plotted_any = False
                for i, comp in enumerate(regime_params):
                    if 'mean' in comp and len(comp['mean']) >= 2:
                        mean = comp['mean'][:2]  # First 2 dimensions
                        ax.scatter(mean[0], mean[1], s=100, label=f'Comp {i}')
                        plotted_any = True

                if plotted_any:
                    ax.set_title('Mean Vectors (2D Projection)')
                    ax.set_xlabel('Feature 1')
                    ax.set_ylabel('Feature 2')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, 'No mean vector data', ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'No component data', ha='center', va='center', transform=ax.transAxes)

            # Plot covariance trace
            ax = axes[1, 1]
            if regime_params and len(regime_params) > 0:
                cov_traces = []
                for comp in regime_params:
                    if 'covariance' in comp:
                        cov_traces.append(np.trace(comp['covariance']))
                    else:
                        cov_traces.append(0)

                if cov_traces:
                    ax.bar(range(len(cov_traces)), cov_traces, color='green', alpha=0.7)
                    ax.set_title('Covariance Matrix Trace')
                    ax.set_xlabel('Component')
                    ax.set_ylabel('Trace(Σ)')
                else:
                    ax.text(0.5, 0.5, 'No covariance data', ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, 'No component data', ha='center', va='center', transform=ax.transAxes)

        else:
            # No data available for this regime
            for ax in axes.flat:
                ax.text(0.5, 0.5, f'No data for regime {regime_idx}',
                       ha='center', va='center', transform=ax.transAxes)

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

        # Define colors for each regime
        regime_colors_plotly = {
            0: '#2E86AB',  # ST - Stable Trend (Blue)
            1: '#A23B72',  # VT - Volatile Trend (Magenta)
            2: '#F18F01',  # RC - Range Consolidation (Orange)
            3: '#C73E1D',  # RHA - Reversal/High Absorption (Red)
            4: '#6B2D5C',  # HPEM - High Pressure/Extreme Move (Purple)
            5: '#878787'   # AMB - Ambiguous (Gray)
        }

        regime_names = {
            0: 'Stable Trend (ST)',
            1: 'Volatile Trend (VT)',
            2: 'Range Consolidation (RC)',
            3: 'Reversal/High Absorption (RHA)',
            4: 'High Pressure/Extreme Move (HPEM)',
            5: 'Ambiguous (AMB)'
        }

        # Add traces for each regime
        for regime in range(6):
            mask = predictions == regime
            if np.any(mask):
                fig.add_trace(go.Scatter3d(
                    x=features.iloc[mask, feature_indices[0]],
                    y=features.iloc[mask, feature_indices[1]],
                    z=features.iloc[mask, feature_indices[2]],
                    mode='markers',
                    marker=dict(
                        size=4,
                        opacity=0.7,
                        color=regime_colors_plotly[regime]
                    ),
                    name=regime_names[regime]
                ))

        fig.update_layout(
            title='3D Regime Trajectory',
            scene=dict(
                xaxis_title=f'Feature {feature_indices[0]}' if feature_indices[0] < len(features.columns) else features.columns[feature_indices[0]],
                yaxis_title=f'Feature {feature_indices[1]}' if feature_indices[1] < len(features.columns) else features.columns[feature_indices[1]],
                zaxis_title=f'Feature {feature_indices[2]}' if feature_indices[2] < len(features.columns) else features.columns[feature_indices[2]]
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
        else:
            print("⚠️ No training history available for visualization")

        # Factor decomposition
        if (self.trainer.model and hasattr(self.trainer.model, 'fhmv_params_')
            and self.trainer.model.fhmv_params_):
            fig = self.specialized_viz.plot_factor_decomposition(
                self.trainer.model.fhmv_params_,
                save_path=f"{save_dir}/factor_decomposition.png"
            )
            plt.show()
        else:
            print("⚠️ No FHMV parameters available for factor decomposition")

    def visualize_predictions(self, test_data: pd.DataFrame,
                            save_dir: str = 'visualizations'):
        """Create all prediction visualizations."""
        os.makedirs(save_dir, exist_ok=True)

        try:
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
                print(f"📊 3D trajectory saved: {save_dir}/3d_trajectory.html")

        except Exception as e:
            print(f"⚠️ Error creating prediction visualizations: {e}")

    def generate_full_report(self, test_data: Optional[pd.DataFrame] = None,
                           output_path: str = 'fhmv_full_report.html'):
        """Generate comprehensive HTML report with all visualizations."""

        try:
            # Collect all results
            model_results = {
                'training_history': self.trainer.training_history,
                'best_log_likelihood': self.trainer.best_log_likelihood,
                'model_config': self.trainer.config
            }

            # Add results from latest training session
            if self.trainer.training_history:
                latest_session = self.trainer.training_history[-1]
                if 'results' in latest_session:
                    model_results.update(latest_session['results'])

            if test_data is not None:
                try:
                    eval_results = self.trainer.evaluate_model(test_data)
                    model_results.update(eval_results)
                except Exception as e:
                    print(f"⚠️ Warning: Could not evaluate on test data: {e}")

            # Generate report
            self.viz_system.generate_html_report(model_results, output_path)

            print(f"📊 Full report generated: {output_path}")

        except Exception as e:
            print(f"⚠️ Error generating full report: {e}")


# ==================== USAGE EXAMPLE ====================

def example_usage():
    """
    Example of how to use the visualization system with FHMV trainer.
    """
    print("🎨 FHMV Visualization System - Ready for Integration!")
    print("📊 Features available:")
    print("   • Comprehensive training dashboards")
    print("   • Real-time training monitoring")
    print("   • Advanced prediction analysis")
    print("   • Factor decomposition plots")
    print("   • 3D regime trajectory visualization")
    print("   • Interactive HTML reports")
    print("   • Professional quality charts and plots")


if __name__ == "__main__":
    example_usage()
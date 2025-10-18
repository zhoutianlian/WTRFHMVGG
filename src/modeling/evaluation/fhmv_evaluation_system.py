# fhmv_evaluation_system.py

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from scipy import stats
from scipy.special import gammaln, digamma
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""
    # Core Performance
    log_likelihood: float
    aic: float
    bic: float
    perplexity: float
    
    # Prediction Metrics
    accuracy: Optional[float]
    precision: Dict[int, float]
    recall: Dict[int, float]
    f1_score: Dict[int, float]
    confusion_matrix: Optional[np.ndarray]
    
    # Stability Metrics
    convergence_rate: float
    parameter_stability: Dict[str, float]
    numerical_stability_score: float
    
    # Regime Analysis
    regime_persistence: Dict[int, float]
    regime_transitions: np.ndarray
    regime_durations: Dict[int, List[int]]
    regime_probabilities: Dict[int, float]
    
    # Factor Analysis
    factor_contributions: Dict[str, np.ndarray]
    factor_correlations: np.ndarray
    factor_importance: Dict[str, float]
    
    # Statistical Tests
    ljung_box_pvalue: float
    jarque_bera_pvalue: float
    ks_test_results: Dict[int, float]
    
    # Quality Metrics
    entropy: float
    mutual_information: float
    silhouette_score: float
    calinski_harabasz_score: float
    
    # Time Analysis
    state_duration_stats: Dict[int, Dict[str, float]]
    transition_probabilities: np.ndarray
    stationary_distribution: np.ndarray


class FHMVEvaluationSystem:
    """
    Comprehensive evaluation system for FHMV models.
    Provides extensive metrics, statistical tests, and visualizations.
    """
    
    def __init__(self, model, trainer=None):
        """
        Initialize evaluation system.
        
        Args:
            model: Trained FHMVCoreEngine instance
            trainer: Optional FHMVUnifiedTrainer instance
        """
        self.model = model
        self.trainer = trainer
        self.metrics = None
        self.evaluation_history = []
        
        # Extract model parameters
        self.num_regimes = model.num_fhmv_regimes
        self.num_features = model.num_features
        self.regime_names = ['ST', 'VT', 'RC', 'RHA', 'HPEM', 'AMB']
        
    def evaluate(self, data: pd.DataFrame, true_labels: Optional[np.ndarray] = None,
                 feature_names: Optional[List[str]] = None) -> EvaluationMetrics:
        """
        Perform comprehensive model evaluation.
        
        Args:
            data: Test data DataFrame
            true_labels: Optional true regime labels
            feature_names: Optional feature names
            
        Returns:
            EvaluationMetrics object with all metrics
        """
        if feature_names is None:
            feature_names = ['LM', 'SR', 'Abs', 'RoC', 'RoC2', 'P', 'T', 'Vol', 'RPN', 'Delta']
        
        print("🔍 Starting Comprehensive Model Evaluation...")
        
        # Get predictions and probabilities
        predictions = self.model.get_most_likely_state_sequence(data[feature_names])
        probabilities = self.model.get_state_probabilities(data[feature_names])
        
        # Calculate all metrics
        metrics = self._calculate_all_metrics(
            data[feature_names], predictions, probabilities, true_labels
        )
        
        self.metrics = metrics
        self.evaluation_history.append({
            'timestamp': pd.Timestamp.now(),
            'metrics': metrics
        })
        
        return metrics
    
    def _calculate_all_metrics(self, data: pd.DataFrame, predictions: np.ndarray,
                               probabilities: np.ndarray, 
                               true_labels: Optional[np.ndarray]) -> EvaluationMetrics:
        """Calculate all evaluation metrics."""
        
        # Core performance metrics
        log_likelihood = self._calculate_log_likelihood(data, probabilities)
        aic = self._calculate_aic(log_likelihood)
        bic = self._calculate_bic(log_likelihood, len(data))
        perplexity = self._calculate_perplexity(log_likelihood, len(data))
        
        # Prediction metrics (if true labels available)
        if true_labels is not None:
            accuracy, precision, recall, f1, conf_matrix = self._calculate_prediction_metrics(
                predictions, true_labels
            )
        else:
            accuracy = precision = recall = f1 = conf_matrix = None
        
        # Stability metrics
        convergence_rate = self._calculate_convergence_rate()
        parameter_stability = self._calculate_parameter_stability()
        numerical_stability = self._calculate_numerical_stability(probabilities)
        
        # Regime analysis
        regime_persistence = self._calculate_regime_persistence(predictions)
        regime_transitions = self._calculate_transition_matrix(predictions)
        regime_durations = self._calculate_regime_durations(predictions)
        regime_probs = self._calculate_regime_probabilities(probabilities)
        
        # Factor analysis
        factor_contributions = self._calculate_factor_contributions()
        factor_correlations = self._calculate_factor_correlations(data)
        factor_importance = self._calculate_factor_importance(factor_contributions)
        
        # Statistical tests
        ljung_box = self._ljung_box_test(predictions)
        jarque_bera = self._jarque_bera_test(data)
        ks_tests = self._kolmogorov_smirnov_tests(data, predictions)
        
        # Quality metrics
        entropy = self._calculate_entropy(probabilities)
        mutual_info = self._calculate_mutual_information(data, predictions)
        silhouette = self._calculate_silhouette_score(data, predictions)
        calinski = self._calculate_calinski_harabasz_score(data, predictions)
        
        # Time analysis
        duration_stats = self._calculate_duration_statistics(predictions)
        transition_probs = regime_transitions
        stationary_dist = self._calculate_stationary_distribution(transition_probs)
        
        return EvaluationMetrics(
            log_likelihood=log_likelihood,
            aic=aic,
            bic=bic,
            perplexity=perplexity,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            confusion_matrix=conf_matrix,
            convergence_rate=convergence_rate,
            parameter_stability=parameter_stability,
            numerical_stability_score=numerical_stability,
            regime_persistence=regime_persistence,
            regime_transitions=regime_transitions,
            regime_durations=regime_durations,
            regime_probabilities=regime_probs,
            factor_contributions=factor_contributions,
            factor_correlations=factor_correlations,
            factor_importance=factor_importance,
            ljung_box_pvalue=ljung_box,
            jarque_bera_pvalue=jarque_bera,
            ks_test_results=ks_tests,
            entropy=entropy,
            mutual_information=mutual_info,
            silhouette_score=silhouette,
            calinski_harabasz_score=calinski,
            state_duration_stats=duration_stats,
            transition_probabilities=transition_probs,
            stationary_distribution=stationary_dist
        )
    
    # =============== METRIC CALCULATION METHODS ===============
    
    def _calculate_log_likelihood(self, data: pd.DataFrame, probabilities: np.ndarray) -> float:
        """Calculate model log-likelihood."""
        log_probs = np.log(np.maximum(probabilities, 1e-10))
        return np.sum(np.max(log_probs, axis=1))
    
    def _calculate_aic(self, log_likelihood: float) -> float:
        """Calculate Akaike Information Criterion."""
        # Estimate number of parameters
        n_params = self._estimate_num_parameters()
        return 2 * n_params - 2 * log_likelihood
    
    def _calculate_bic(self, log_likelihood: float, n_samples: int) -> float:
        """Calculate Bayesian Information Criterion."""
        n_params = self._estimate_num_parameters()
        return np.log(n_samples) * n_params - 2 * log_likelihood
    
    def _calculate_perplexity(self, log_likelihood: float, n_samples: int) -> float:
        """Calculate model perplexity."""
        return np.exp(-log_likelihood / n_samples)
    
    def _estimate_num_parameters(self) -> int:
        """Estimate total number of model parameters."""
        # This is an approximation - adjust based on your model structure
        n_states = self.model.num_combined_fhmv_states
        n_features = self.num_features
        n_mix = self.model.num_stmm_mix_components
        
        # Transition parameters + emission parameters + initial probs
        n_params = (n_states * n_states +  # Transitions
                   n_states * n_mix * (1 + n_features + n_features * n_features + 1) +  # Emissions
                   n_states)  # Initial
        
        return n_params
    
    def _calculate_prediction_metrics(self, predictions: np.ndarray, 
                                     true_labels: np.ndarray) -> Tuple:
        """Calculate prediction accuracy metrics."""
        accuracy = np.mean(predictions == true_labels)
        
        # Per-regime metrics
        precision = {}
        recall = {}
        f1_score = {}
        
        for regime in range(self.num_regimes):
            tp = np.sum((predictions == regime) & (true_labels == regime))
            fp = np.sum((predictions == regime) & (true_labels != regime))
            fn = np.sum((predictions != regime) & (true_labels == regime))
            
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            
            precision[regime] = prec
            recall[regime] = rec
            f1_score[regime] = f1
        
        conf_matrix = confusion_matrix(true_labels, predictions)
        
        return accuracy, precision, recall, f1_score, conf_matrix
    
    def _calculate_convergence_rate(self) -> float:
        """Calculate EM convergence rate from training history."""
        if self.trainer and hasattr(self.trainer, 'training_history'):
            # Extract likelihood progression from training attempts
            try:
                last_training = self.trainer.training_history[-1]
                attempts = last_training['results'].get('training_attempts', [])
                if attempts:
                    likelihoods = [a['likelihood'] for a in attempts 
                                  if 'likelihood' in a and not np.isinf(a['likelihood'])]
                    if len(likelihoods) > 1:
                        # Calculate average improvement rate
                        improvements = np.diff(likelihoods)
                        return np.mean(improvements[improvements > 0])
            except:
                pass
        return 0.0
    
    def _calculate_parameter_stability(self) -> Dict[str, float]:
        """Assess stability of model parameters."""
        stability = {}
        
        if hasattr(self.model, 'fhmv_params_'):
            params = self.model.fhmv_params_
            
            # Check persistence parameters
            p_persistence = params.get('p_persistence', [])
            if len(p_persistence) > 0:
                stability['persistence_variance'] = np.var(p_persistence)
            
            # Check magnitude parameters
            for key in ['c1_persistence', 'm1_jump', 'l1_leverage', 'sigma_sq_overall']:
                if key in params:
                    # Check if parameter is near bounds (indicates potential instability)
                    val = params[key]
                    if hasattr(self.model, 'fhmv_magnitude_param_bounds'):
                        bounds = self.model.fhmv_magnitude_param_bounds.get(key, (0, 1))
                        relative_position = (val - bounds[0]) / (bounds[1] - bounds[0])
                        stability[f'{key}_stability'] = min(relative_position, 1 - relative_position) * 2
        
        return stability
    
    def _calculate_numerical_stability(self, probabilities: np.ndarray) -> float:
        """Assess numerical stability of probability calculations."""
        # Check for NaN or Inf values
        if np.any(np.isnan(probabilities)) or np.any(np.isinf(probabilities)):
            return 0.0
        
        # Check probability sum (should be close to 1 for each time step)
        row_sums = np.sum(probabilities, axis=1)
        sum_deviation = np.mean(np.abs(row_sums - 1.0))
        
        # Check for extreme probabilities
        extreme_prob_ratio = np.sum((probabilities < 1e-6) | (probabilities > 1 - 1e-6)) / probabilities.size
        
        stability_score = (1 - sum_deviation) * (1 - extreme_prob_ratio)
        return max(0, min(1, stability_score))
    
    def _calculate_regime_persistence(self, predictions: np.ndarray) -> Dict[int, float]:
        """Calculate regime persistence (tendency to stay in same state)."""
        persistence = {}
        
        for regime in range(self.num_regimes):
            regime_mask = predictions == regime
            if np.any(regime_mask):
                # Count consecutive occurrences
                changes = np.diff(np.concatenate(([0], regime_mask.astype(int), [0])))
                starts = np.where(changes == 1)[0]
                ends = np.where(changes == -1)[0]
                
                if len(starts) > 0:
                    durations = ends - starts
                    avg_duration = np.mean(durations)
                    persistence[regime] = avg_duration
                else:
                    persistence[regime] = 0
            else:
                persistence[regime] = 0
        
        return persistence
    
    def _calculate_transition_matrix(self, predictions: np.ndarray) -> np.ndarray:
        """Calculate empirical transition matrix from predictions."""
        trans_matrix = np.zeros((self.num_regimes, self.num_regimes))
        
        for i in range(len(predictions) - 1):
            from_state = predictions[i]
            to_state = predictions[i + 1]
            trans_matrix[from_state, to_state] += 1
        
        # Normalize rows
        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        trans_matrix = np.divide(trans_matrix, row_sums, 
                                 where=row_sums > 0, out=trans_matrix)
        
        return trans_matrix
    
    def _calculate_regime_durations(self, predictions: np.ndarray) -> Dict[int, List[int]]:
        """Calculate duration distributions for each regime."""
        durations = {i: [] for i in range(self.num_regimes)}
        
        current_regime = predictions[0]
        current_duration = 1
        
        for i in range(1, len(predictions)):
            if predictions[i] == current_regime:
                current_duration += 1
            else:
                durations[current_regime].append(current_duration)
                current_regime = predictions[i]
                current_duration = 1
        
        # Add final duration
        durations[current_regime].append(current_duration)
        
        return durations
    
    def _calculate_regime_probabilities(self, probabilities: np.ndarray) -> Dict[int, float]:
        """Calculate average probability for each regime."""
        regime_probs = {}
        
        for regime in range(self.num_regimes):
            regime_probs[regime] = np.mean(probabilities[:, regime])
        
        return regime_probs
    
    def _calculate_factor_contributions(self) -> Dict[str, np.ndarray]:
        """Calculate factor contributions to overall variance."""
        contributions = {}
        
        if hasattr(self.model, 'fhmv_params_'):
            params = self.model.fhmv_params_
            
            # Persistence factor contribution
            c1 = params.get('c1_persistence', 1.0)
            theta_c = params.get('theta_c_persistence', 0.5)
            persistence_contrib = []
            for n in range(self.model.num_persistence_chains):
                contrib = 1.0 + (theta_c ** n) * (c1 - 1.0)
                persistence_contrib.append(contrib)
            contributions['persistence'] = np.array(persistence_contrib)
            
            # Jump factor contribution
            m1 = params.get('m1_jump', 1.0)
            contributions['jump'] = np.array([1.0, m1])
            
            # Leverage factor contribution
            l1 = params.get('l1_leverage', 1.0)
            contributions['leverage'] = np.array([1.0, l1])
            
            # Overall variance
            contributions['sigma_sq'] = np.array([params.get('sigma_sq_overall', 1.0)])
        
        return contributions
    
    def _calculate_factor_correlations(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate correlations between factors/features."""
        return data.corr().values
    
    def _calculate_factor_importance(self, 
                                    factor_contributions: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate relative importance of each factor."""
        importance = {}
        
        total_contribution = 0
        for factor, contrib in factor_contributions.items():
            if factor != 'sigma_sq':  # Exclude overall variance
                factor_effect = np.mean(np.abs(contrib - 1.0))
                importance[factor] = factor_effect
                total_contribution += factor_effect
        
        # Normalize to percentages
        if total_contribution > 0:
            for factor in importance:
                importance[factor] = importance[factor] / total_contribution
        
        return importance
    
    def _ljung_box_test(self, predictions: np.ndarray, lags: int = 10) -> float:
        """Perform Ljung-Box test for autocorrelation in residuals."""
        # Use prediction changes as proxy for residuals
        changes = np.diff(predictions)
        
        n = len(changes)
        acf = np.correlate(changes - np.mean(changes), 
                          changes - np.mean(changes), mode='full')[n-1:] / n
        acf = acf / acf[0]
        acf = acf[1:lags+1]
        
        # Ljung-Box statistic
        lb_stat = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags+1)))
        
        # p-value from chi-square distribution
        from scipy.stats import chi2
        p_value = 1 - chi2.cdf(lb_stat, lags)
        
        return p_value
    
    def _jarque_bera_test(self, data: pd.DataFrame) -> float:
        """Perform Jarque-Bera normality test on features."""
        # Test on first principal component
        from sklearn.decomposition import PCA
        
        pca = PCA(n_components=1)
        pc1 = pca.fit_transform(data).flatten()
        
        # Jarque-Bera test
        from scipy import stats
        jb_stat, p_value = stats.jarque_bera(pc1)
        
        return p_value
    
    def _kolmogorov_smirnov_tests(self, data: pd.DataFrame, 
                                  predictions: np.ndarray) -> Dict[int, float]:
        """Perform K-S tests for regime-specific distributions."""
        ks_results = {}
        
        for regime in range(self.num_regimes):
            regime_mask = predictions == regime
            if np.sum(regime_mask) > 1:
                # Test first feature's distribution
                regime_data = data.iloc[regime_mask, 0].values
                
                # Test against normal distribution
                _, p_value = stats.kstest(regime_data, 'norm', 
                                         args=(np.mean(regime_data), np.std(regime_data)))
                ks_results[regime] = p_value
            else:
                ks_results[regime] = np.nan
        
        return ks_results
    
    def _calculate_entropy(self, probabilities: np.ndarray) -> float:
        """Calculate average entropy of state probabilities."""
        # Avoid log(0)
        safe_probs = np.maximum(probabilities, 1e-10)
        entropy = -np.sum(safe_probs * np.log(safe_probs), axis=1)
        return np.mean(entropy)
    
    def _calculate_mutual_information(self, data: pd.DataFrame, 
                                     predictions: np.ndarray) -> float:
        """Calculate mutual information between features and predictions."""
        from sklearn.metrics import mutual_info_score
        
        # Use first feature as proxy
        feature_discretized = pd.qcut(data.iloc[:, 0], q=10, labels=False)
        mi = mutual_info_score(feature_discretized, predictions)
        
        return mi
    
    def _calculate_silhouette_score(self, data: pd.DataFrame, 
                                   predictions: np.ndarray) -> float:
        """Calculate silhouette score for regime clustering quality."""
        from sklearn.metrics import silhouette_score
        
        if len(np.unique(predictions)) > 1:
            score = silhouette_score(data.values, predictions)
        else:
            score = 0.0
        
        return score
    
    def _calculate_calinski_harabasz_score(self, data: pd.DataFrame, 
                                          predictions: np.ndarray) -> float:
        """Calculate Calinski-Harabasz score for clustering quality."""
        from sklearn.metrics import calinski_harabasz_score
        
        if len(np.unique(predictions)) > 1:
            score = calinski_harabasz_score(data.values, predictions)
        else:
            score = 0.0
        
        return score
    
    def _calculate_duration_statistics(self, predictions: np.ndarray) -> Dict[int, Dict[str, float]]:
        """Calculate detailed duration statistics for each regime."""
        durations = self._calculate_regime_durations(predictions)
        stats = {}
        
        for regime in range(self.num_regimes):
            regime_durations = durations[regime]
            if regime_durations:
                stats[regime] = {
                    'mean': np.mean(regime_durations),
                    'std': np.std(regime_durations),
                    'min': np.min(regime_durations),
                    'max': np.max(regime_durations),
                    'median': np.median(regime_durations)
                }
            else:
                stats[regime] = {
                    'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0
                }
        
        return stats
    
    def _calculate_stationary_distribution(self, transition_matrix: np.ndarray) -> np.ndarray:
        """Calculate stationary distribution from transition matrix."""
        eigenvalues, eigenvectors = np.linalg.eig(transition_matrix.T)
        
        # Find eigenvector with eigenvalue 1
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        
        # Normalize
        stationary = stationary / np.sum(stationary)
        
        return np.abs(stationary)
    
    # =============== VISUALIZATION METHODS ===============
    
    def create_comprehensive_report(self, save_path: str = 'evaluation_report.html'):
        """Create comprehensive HTML evaluation report with all visualizations."""
        if self.metrics is None:
            raise ValueError("No evaluation metrics available. Run evaluate() first.")
        
        # Create plotly figure with subplots
        fig = make_subplots(
            rows=4, cols=3,
            subplot_titles=(
                'Log-Likelihood Progression', 'Regime Distribution', 'Confusion Matrix',
                'Transition Matrix', 'Factor Contributions', 'Regime Persistence',
                'State Duration Distribution', 'Feature Correlations', 'Prediction Confidence',
                'Quality Metrics Comparison', 'Statistical Test Results', 'Entropy Over Time'
            ),
            specs=[
                [{'type': 'scatter'}, {'type': 'bar'}, {'type': 'heatmap'}],
                [{'type': 'heatmap'}, {'type': 'bar'}, {'type': 'bar'}],
                [{'type': 'box'}, {'type': 'heatmap'}, {'type': 'histogram'}],
                [{'type': 'bar'}, {'type': 'bar'}, {'type': 'scatter'}]
            ]
        )
        
        # Add visualizations
        self._add_performance_plots(fig)
        self._add_regime_analysis_plots(fig)
        self._add_statistical_plots(fig)
        self._add_quality_plots(fig)
        
        # Update layout
        fig.update_layout(
            title_text=f"FHMV Model Evaluation Report - {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
            height=2000,
            showlegend=True
        )
        
        # Save as HTML
        fig.write_html(save_path)
        print(f"📊 Comprehensive evaluation report saved to: {save_path}")
        
        return fig
    
    def _add_performance_plots(self, fig):
        """Add performance-related plots to figure."""
        # This would add various performance visualizations
        # Implementation depends on available data
        pass
    
    def _add_regime_analysis_plots(self, fig):
        """Add regime analysis plots to figure."""
        if self.metrics.regime_transitions is not None:
            # Transition matrix heatmap
            fig.add_trace(
                go.Heatmap(
                    z=self.metrics.regime_transitions,
                    x=self.regime_names,
                    y=self.regime_names,
                    colorscale='Blues'
                ),
                row=2, col=1
            )
    
    def _add_statistical_plots(self, fig):
        """Add statistical analysis plots to figure."""
        # Statistical test results
        if self.metrics.ks_test_results:
            regimes = list(self.metrics.ks_test_results.keys())
            p_values = list(self.metrics.ks_test_results.values())
            
            fig.add_trace(
                go.Bar(x=[self.regime_names[r] for r in regimes], y=p_values),
                row=4, col=2
            )
    
    def _add_quality_plots(self, fig):
        """Add quality metric plots to figure."""
        # Quality metrics comparison
        quality_metrics = {
            'Entropy': self.metrics.entropy,
            'Mutual Information': self.metrics.mutual_information,
            'Silhouette Score': self.metrics.silhouette_score,
            'Numerical Stability': self.metrics.numerical_stability_score
        }
        
        fig.add_trace(
            go.Bar(x=list(quality_metrics.keys()), y=list(quality_metrics.values())),
            row=4, col=1
        )
    
    def print_evaluation_summary(self):
        """Print a formatted summary of evaluation metrics."""
        if self.metrics is None:
            print("No evaluation metrics available. Run evaluate() first.")
            return
        
        print("\n" + "="*60)
        print("📊 FHMV MODEL EVALUATION SUMMARY")
        print("="*60)
        
        # Performance Metrics
        print("\n🎯 PERFORMANCE METRICS")
        print("-"*30)
        print(f"Log-Likelihood: {self.metrics.log_likelihood:.4f}")
        print(f"AIC: {self.metrics.aic:.4f}")
        print(f"BIC: {self.metrics.bic:.4f}")
        print(f"Perplexity: {self.metrics.perplexity:.4f}")
        
        # Prediction Accuracy (if available)
        if self.metrics.accuracy is not None:
            print(f"\n🎯 PREDICTION ACCURACY")
            print("-"*30)
            print(f"Overall Accuracy: {self.metrics.accuracy:.3%}")
            print("\nPer-Regime F1 Scores:")
            for regime, f1 in self.metrics.f1_score.items():
                regime_name = self.regime_names[regime] if regime < len(self.regime_names) else f'R{regime}'
                print(f"  {regime_name}: {f1:.3f}")
        
        # Stability Metrics
        print(f"\n🔧 STABILITY METRICS")
        print("-"*30)
        print(f"Numerical Stability Score: {self.metrics.numerical_stability_score:.3f}")
        print(f"Convergence Rate: {self.metrics.convergence_rate:.4f}")
        
        # Regime Analysis
        print(f"\n🎭 REGIME ANALYSIS")
        print("-"*30)
        print("Average Regime Persistence (timesteps):")
        for regime, persistence in self.metrics.regime_persistence.items():
            regime_name = self.regime_names[regime] if regime < len(self.regime_names) else f'R{regime}'
            print(f"  {regime_name}: {persistence:.1f}")
        
        # Factor Importance
        if self.metrics.factor_importance:
            print(f"\n🔬 FACTOR IMPORTANCE")
            print("-"*30)
            for factor, importance in self.metrics.factor_importance.items():
                print(f"  {factor}: {importance:.1%}")
        
        # Statistical Tests
        print(f"\n📈 STATISTICAL TESTS")
        print("-"*30)
        print(f"Ljung-Box p-value: {self.metrics.ljung_box_pvalue:.4f}")
        print(f"Jarque-Bera p-value: {self.metrics.jarque_bera_pvalue:.4f}")
        
        # Quality Metrics
        print(f"\n✨ QUALITY METRICS")
        print("-"*30)
        print(f"Entropy: {self.metrics.entropy:.4f}")
        print(f"Mutual Information: {self.metrics.mutual_information:.4f}")
        print(f"Silhouette Score: {self.metrics.silhouette_score:.4f}")
        
        print("\n" + "="*60)


# Integration function for use with existing trainer
def evaluate_fhmv_model(trainer, test_data: pd.DataFrame, 
                        true_labels: Optional[np.ndarray] = None,
                        create_report: bool = True) -> FHMVEvaluationSystem:
    """
    Convenience function to evaluate FHMV model from trainer.
    
    Args:
        trainer: FHMVUnifiedTrainer instance with trained model
        test_data: Test data for evaluation
        true_labels: Optional true regime labels
        create_report: Whether to create HTML report
        
    Returns:
        FHMVEvaluationSystem instance with evaluation results
    """
    if trainer.model is None:
        raise ValueError("No trained model in trainer. Train model first.")
    
    # Create evaluation system
    evaluator = FHMVEvaluationSystem(trainer.model, trainer)
    
    # Run evaluation
    metrics = evaluator.evaluate(test_data, true_labels, trainer.feature_names)
    
    # Print summary
    evaluator.print_evaluation_summary()
    
    # Create report if requested
    if create_report:
        report_path = f"fhmv_evaluation_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.html"
        evaluator.create_comprehensive_report(report_path)
    
    return evaluator
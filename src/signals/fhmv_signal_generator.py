# fhmv/signals/signal_generation_module.py

import pandas as pd
import numpy as np
from typing import Dict, Any

# FHMV Regime constants
FHMV_REGIME_ST = "ST"; FHMV_REGIME_VT = "VT"; FHMV_REGIME_RC = "RC"
FHMV_REGIME_RHA = "RHA"; FHMV_REGIME_HPEM = "HPEM"; FHMV_REGIME_AMB = "AMB"


class FHMVSignalGenerator:
    """
    FHMV Signal Generation Module.
    Orchestrates signal generation based on FHMV state inference.
    Integrates with the core FHMV engine to generate trading signals.
    """
    
    def __init__(self, config: dict):
        """
        Initializes the FHMVSignalGenerator with configurations.
        """
        self.config = config
        self.signal_config = config.get("signal_generation", {})
        
        # Regime mapping from indices to names
        self.regime_names_map = {
            0: FHMV_REGIME_ST, 1: FHMV_REGIME_VT, 2: FHMV_REGIME_RC,
            3: FHMV_REGIME_RHA, 4: FHMV_REGIME_HPEM, 5: FHMV_REGIME_AMB
        }
        
        # Signal generation parameters
        self.confidence_thresholds = self.signal_config.get("confidence_thresholds", {
            "high": 0.8,
            "medium": 0.6,
            "low": 0.4
        })
        
        # RC boundary parameters for Range Compression regime
        self.rc_boundary_params = self.signal_config.get("rc_boundary_params", {
            "window": 20,
            "std_multiplier": 2.0,
            "min_window": 5
        })
        
        print("FHMVSignalGenerator initialized.")
    
    def generate_signal(self, 
                       fhmv_state_idx: int,
                       current_features: pd.Series,
                       historical_features: pd.DataFrame,
                       fhmv_state_probabilities: np.ndarray = None) -> Dict[str, Any]:
        """
        Generate trading signal based on FHMV regime state.
        
        Args:
            fhmv_state_idx: Current FHMV regime index
            current_features: Current feature values
            historical_features: Historical feature DataFrame
            fhmv_state_probabilities: State probabilities for confidence calculation
            
        Returns:
            Dictionary containing signal information
        """
        timestamp = current_features.name if hasattr(current_features, 'name') else pd.Timestamp.now()
        regime_name = self.regime_names_map.get(fhmv_state_idx, FHMV_REGIME_AMB)
        
        # Calculate base confidence from state probabilities
        base_confidence = self._calculate_confidence(fhmv_state_probabilities, fhmv_state_idx)
        
        # Generate regime-specific signal
        signal_result = self._generate_regime_signal(
            regime_name, current_features, historical_features, base_confidence
        )
        
        # Structure final signal
        return {
            "timestamp": timestamp,
            "fhmv_regime": regime_name,
            "regime_idx": fhmv_state_idx,
            "signal_action": signal_result["action"],
            "signal_type": signal_result["type"],
            "confidence": signal_result["confidence"],
            "strategy_name": signal_result["strategy"],
            "price_target": signal_result.get("price_target"),
            "stop_loss": signal_result.get("stop_loss"),
            "details": signal_result["details"]
        }
    
    def _calculate_confidence(self, state_probabilities: np.ndarray, current_state: int) -> float:
        """
        Calculate confidence based on state probabilities.
        """
        if state_probabilities is None:
            return 0.5  # Default confidence
        
        if current_state < len(state_probabilities):
            prob = state_probabilities[current_state]
            # Convert probability to confidence score
            return min(prob * 1.2, 1.0)  # Slight boost but cap at 1.0
        
        return 0.5
    
    def _generate_regime_signal(self, regime_name: str, current_features: pd.Series, 
                               historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal based on specific FHMV regime.
        """
        if regime_name == FHMV_REGIME_RC:
            return self._generate_rc_signal(current_features, historical_features, base_confidence)
        elif regime_name == FHMV_REGIME_VT:
            return self._generate_vt_signal(current_features, historical_features, base_confidence)
        elif regime_name == FHMV_REGIME_RHA:
            return self._generate_rha_signal(current_features, historical_features, base_confidence)
        elif regime_name == FHMV_REGIME_ST:
            return self._generate_st_signal(current_features, historical_features, base_confidence)
        elif regime_name == FHMV_REGIME_HPEM:
            return self._generate_hpem_signal(current_features, historical_features, base_confidence)
        elif regime_name == FHMV_REGIME_AMB:
            return self._generate_amb_signal(current_features, historical_features, base_confidence)
        else:
            return self._generate_default_signal(regime_name, base_confidence)
    
    def _generate_rc_signal(self, current_features: pd.Series, 
                           historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for Range Compression (RC) regime.
        Uses dynamic boundaries and CLAD-like logic.
        """
        # Calculate dynamic boundaries
        if 'price' in historical_features.columns:
            price_series = historical_features['price']
        elif 'close' in historical_features.columns:
            price_series = historical_features['close']
        else:
            # Fallback to a price-like feature
            price_cols = [col for col in historical_features.columns if 'price' in col.lower()]
            if price_cols:
                price_series = historical_features[price_cols[0]]
            else:
                return self._generate_default_signal("RC", base_confidence)
        
        boundaries = self._calculate_dynamic_boundaries(price_series)
        current_price = current_features.get('price', current_features.get('close', 0))
        
        if np.isnan(boundaries["upper"]) or np.isnan(boundaries["lower"]):
            return {
                "action": "HOLD",
                "type": "NO_SIGNAL",
                "confidence": base_confidence * 0.5,
                "strategy": "RC_NO_BOUNDARIES",
                "details": {"reason": "Insufficient data for dynamic boundaries"}
            }
        
        # CLAD logic: Look for boundary tests
        upper_distance = (boundaries["upper"] - current_price) / current_price
        lower_distance = (current_price - boundaries["lower"]) / current_price
        
        if upper_distance < 0.02:  # Near upper boundary
            return {
                "action": "SELL",
                "type": "BOUNDARY_SIGNAL",
                "confidence": base_confidence * 0.9,
                "strategy": "RC_UPPER_BOUNDARY",
                "price_target": boundaries["lower"],
                "stop_loss": boundaries["upper"] * 1.01,
                "details": {
                    "boundary_type": "upper",
                    "distance_pct": upper_distance * 100,
                    "boundaries": boundaries
                }
            }
        elif lower_distance < 0.02:  # Near lower boundary
            return {
                "action": "BUY",
                "type": "BOUNDARY_SIGNAL",
                "confidence": base_confidence * 0.9,
                "strategy": "RC_LOWER_BOUNDARY",
                "price_target": boundaries["upper"],
                "stop_loss": boundaries["lower"] * 0.99,
                "details": {
                    "boundary_type": "lower",
                    "distance_pct": lower_distance * 100,
                    "boundaries": boundaries
                }
            }
        else:
            return {
                "action": "HOLD",
                "type": "RANGE_BOUND",
                "confidence": base_confidence * 0.7,
                "strategy": "RC_WITHIN_RANGE",
                "details": {
                    "position": "middle",
                    "upper_distance_pct": upper_distance * 100,
                    "lower_distance_pct": lower_distance * 100,
                    "boundaries": boundaries
                }
            }
    
    def _generate_vt_signal(self, current_features: pd.Series, 
                           historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for Volatile Trending (VT) regime.
        Uses momentum and volatility indicators.
        """
        # Look for momentum features
        momentum_features = [col for col in current_features.index if 'momentum' in col.lower() or 'roc' in col.lower()]
        volatility_features = [col for col in current_features.index if 'vol' in col.lower() or 'std' in col.lower()]
        
        if momentum_features:
            momentum = current_features[momentum_features[0]]
            
            if momentum > 0.05:  # Strong positive momentum
                return {
                    "action": "BUY",
                    "type": "MOMENTUM_SIGNAL",
                    "confidence": base_confidence * 0.85,
                    "strategy": "VT_MOMENTUM_LONG",
                    "details": {
                        "momentum_value": momentum,
                        "signal_strength": "strong" if momentum > 0.1 else "moderate"
                    }
                }
            elif momentum < -0.05:  # Strong negative momentum
                return {
                    "action": "SELL",
                    "type": "MOMENTUM_SIGNAL",
                    "confidence": base_confidence * 0.85,
                    "strategy": "VT_MOMENTUM_SHORT",
                    "details": {
                        "momentum_value": momentum,
                        "signal_strength": "strong" if momentum < -0.1 else "moderate"
                    }
                }
        
        return {
            "action": "HOLD",
            "type": "VOLATILITY_WATCH",
            "confidence": base_confidence * 0.6,
            "strategy": "VT_MONITOR",
            "details": {"reason": "High volatility regime, awaiting clear momentum"}
        }
    
    def _generate_rha_signal(self, current_features: pd.Series, 
                            historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for Regime High Activity (RHA) regime.
        Uses liquidation and activity-based signals.
        """
        # Look for liquidation features
        liquidation_features = [col for col in current_features.index if any(x in col.lower() for x in ['liq', 'fll', 'fsl'])]
        
        if liquidation_features and len(liquidation_features) >= 2:
            # Use liquidation imbalance as signal
            liq_long = current_features.get('fll_cwt_kf', current_features.get('liquidation_long', 0))
            liq_short = current_features.get('fsl_cwt_kf', current_features.get('liquidation_short', 0))
            
            if liq_long > 0 and liq_short > 0:
                imbalance = (liq_long - liq_short) / (liq_long + liq_short)
                
                if imbalance > 0.3:  # Long liquidations dominating
                    return {
                        "action": "SELL",
                        "type": "LIQUIDATION_SIGNAL",
                        "confidence": base_confidence * 0.8,
                        "strategy": "RHA_LONG_LIQ_DOMINANCE",
                        "details": {
                            "liquidation_imbalance": imbalance,
                            "long_liquidations": liq_long,
                            "short_liquidations": liq_short
                        }
                    }
                elif imbalance < -0.3:  # Short liquidations dominating
                    return {
                        "action": "BUY",
                        "type": "LIQUIDATION_SIGNAL",
                        "confidence": base_confidence * 0.8,
                        "strategy": "RHA_SHORT_LIQ_DOMINANCE",
                        "details": {
                            "liquidation_imbalance": imbalance,
                            "long_liquidations": liq_long,
                            "short_liquidations": liq_short
                        }
                    }
        
        return {
            "action": "HOLD",
            "type": "HIGH_ACTIVITY",
            "confidence": base_confidence * 0.7,
            "strategy": "RHA_MONITOR",
            "details": {"reason": "High activity regime, monitoring liquidation patterns"}
        }
    
    def _generate_st_signal(self, current_features: pd.Series, 
                           historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for Stable Trending (ST) regime.
        """
        return {
            "action": "HOLD",
            "type": "STABLE_TREND",
            "confidence": base_confidence * 0.8,
            "strategy": "ST_HOLD",
            "details": {"reason": "Stable trending regime, maintaining positions"}
        }
    
    def _generate_hpem_signal(self, current_features: pd.Series, 
                             historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for High Persistence Extreme Movement (HPEM) regime.
        """
        return {
            "action": "HOLD",
            "type": "EXTREME_MOVEMENT",
            "confidence": base_confidence * 0.9,
            "strategy": "HPEM_CAUTIOUS",
            "details": {"reason": "Extreme movement regime, avoiding new positions"}
        }
    
    def _generate_amb_signal(self, current_features: pd.Series, 
                            historical_features: pd.DataFrame, base_confidence: float) -> Dict[str, Any]:
        """
        Generate signal for Ambiguous (AMB) regime.
        """
        return {
            "action": "HOLD",
            "type": "AMBIGUOUS",
            "confidence": base_confidence * 0.3,
            "strategy": "AMB_WAIT",
            "details": {"reason": "Ambiguous regime, waiting for clearer signals"}
        }
    
    def _generate_default_signal(self, regime_name: str, base_confidence: float) -> Dict[str, Any]:
        """
        Generate default signal for unknown regimes.
        """
        return {
            "action": "HOLD",
            "type": "UNKNOWN",
            "confidence": base_confidence * 0.2,
            "strategy": f"{regime_name}_DEFAULT",
            "details": {"reason": f"Unknown regime {regime_name}, default to hold"}
        }
    
    def _calculate_dynamic_boundaries(self, price_series: pd.Series) -> Dict[str, float]:
        """
        Calculate dynamic RC boundaries based on price history.
        """
        if price_series.empty or len(price_series) < self.rc_boundary_params['min_window']:
            return {"upper": np.nan, "lower": np.nan}
        
        window = self.rc_boundary_params['window']
        std_multiplier = self.rc_boundary_params['std_multiplier']
        min_periods = max(1, window // 2, self.rc_boundary_params['min_window'])
        
        # Calculate rolling statistics
        rolling_mean = price_series.rolling(window=window, min_periods=min_periods).mean()
        rolling_std = price_series.rolling(window=window, min_periods=min_periods).std()
        
        if rolling_mean.empty or pd.isna(rolling_mean.iloc[-1]) or \
           rolling_std.empty or pd.isna(rolling_std.iloc[-1]):
            return {"upper": np.nan, "lower": np.nan}
        
        latest_mean = rolling_mean.iloc[-1]
        latest_std = rolling_std.iloc[-1]
        
        upper_boundary = latest_mean + std_multiplier * latest_std
        lower_boundary = latest_mean - std_multiplier * latest_std
        
        return {
            "upper": upper_boundary,
            "lower": lower_boundary,
            "mean": latest_mean,
            "std": latest_std
        }


class FHMVIntegratedTradingSystem:
    """
    Integrated FHMV Trading System that combines:
    - FHMV Core Engine for regime detection
    - Feature Engineering for data processing
    - Signal Generation for trading signals
    - Risk Management for position sizing
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.fhmv_engine = None  # Will be set after training
        self.signal_generator = FHMVSignalGenerator(config)
        
        print("FHMVIntegratedTradingSystem initialized.")
    
    def set_fhmv_engine(self, fhmv_engine):
        """Set the trained FHMV engine."""
        self.fhmv_engine = fhmv_engine
    
    def generate_trading_signal(self, features_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate trading signal using the full FHMV pipeline.
        
        Args:
            features_df: DataFrame with engineered features
            
        Returns:
            Trading signal dictionary
        """
        if self.fhmv_engine is None:
            raise RuntimeError("FHMV engine not set. Call set_fhmv_engine() first.")
        
        # Get regime state from FHMV engine
        state_sequence = self.fhmv_engine.get_most_likely_state_sequence(features_df)
        state_probabilities = self.fhmv_engine.get_state_probabilities(features_df, smoothed=True)
        
        # Use latest state for signal generation
        current_state = state_sequence[-1]
        current_probs = state_probabilities[-1, :] if len(state_probabilities) > 0 else None
        
        # Generate signal
        signal = self.signal_generator.generate_signal(
            fhmv_state_idx=current_state,
            current_features=features_df.iloc[-1],
            historical_features=features_df,
            fhmv_state_probabilities=current_probs
        )
        
        return signal

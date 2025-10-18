"""
PLIE (Pure Liquidation-driven Impact Echo) Features

This module implements the PLIE feature engineering pipeline based on the
methodology developed in the PLIE.ipynb notebook. The implementation includes:

1. Effective pressure calculation
2. Composite market state creation
3. Lookup table generation
4. Kalman filtering for smoothing
5. Resampling to 10-minute frequency
6. PLIE signal level generation

Features generated:
- PLIE_real: Actual price impact
- PLIE: Expected price impact from model
- PLIE_kalman: Kalman-filtered PLIE
- PLIE_real_kalman: Kalman-filtered real impact
- PLIE_diff_kalman: Kalman-filtered difference
- plie_level: Discrete signal levels (-2, -1, 0, 1, 2)
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from pykalman import KalmanFilter
from typing import List, Dict, Optional, Tuple, Any
from tqdm import tqdm
import logging
from datetime import datetime
from .base import BaseAdvancedFeature
from pathlib import Path
import sys

# Import DatabaseManager for data combination/storage utilities
try:
    from src.data_management.database_manager import DatabaseManager
except Exception:
    # Add project root to path and retry
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.data_management.database_manager import DatabaseManager


class PLIEFeature(BaseAdvancedFeature):
    """
    PLIE (Pure Liquidation-driven Impact Echo) Feature Implementation
    
    This class implements the complete PLIE calculation pipeline as described
    in the PLIE notebook, including all preprocessing, calculation, and 
    post-processing steps.
    """
    
    def __init__(self, 
                 liq_window: int = 36,
                 price_window: int = 3,
                 liq_hist_window: int = 24*30*3,
                 min_samples_for_lut: int = 200):
        super().__init__('plie_feature')
        
        # Configuration parameters from notebook
        self.liq_window = liq_window
        self.price_window = price_window  
        self.liq_hist_window = liq_hist_window
        self.min_samples_for_lut = min_samples_for_lut
        
        # Required columns from btc_10min_liquidation table
        self.required_columns = ['time', 'price', 'fll_cwt_kf', 'fsl_cwt_kf']
        
        # Store parameters
        self.parameters = {
            'liq_window': liq_window,
            'price_window': price_window,
            'liq_hist_window': liq_hist_window,
            'min_samples_for_lut': min_samples_for_lut
        }
        
        # Kalman filter parameters
        self.kalman_params = {
            'plie_q': 0.5**2,
            'plie_r': 5**2,
            'real_q': 0.8**2,
            'real_r': 5**2,
            'diff_q': 0.8**2,
            'diff_r': 5**2,
            'p0': 1.0
        }
        
    def validate_input(self, df: pd.DataFrame) -> bool:
        """Validate input data has required columns"""
        return all(col in df.columns for col in self.required_columns)
    
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main calculation method for PLIE features
        
        Args:
            df: DataFrame with 10-minute price and liquidation data
            
        Returns:
            DataFrame with all PLIE features added
        """
        self.log_calculation_start()
        
        if not self.validate_input(df):
            raise ValueError(f"Missing required columns: {self.required_columns}")
        
        df = self.preprocess(df.copy())
        
        # Step 1: Calculate effective pressures
        self.logger.info("Step 1: Calculating effective pressures...")
        df = self.calculate_effective_pressure(df)
        
        # Step 2: Create composite market states
        self.logger.info("Step 2: Creating composite market states...")
        df = self.create_composite_states(df)
        
        # Step 3: Build lookup table and calculate PLIE
        self.logger.info("Step 3: Building lookup table and calculating PLIE...")
        df = self.build_lookup_table(df)
        
        # Step 4: Apply Kalman filtering to PLIE
        self.logger.info("Step 4: Applying Kalman filtering to PLIE...")
        df = self.apply_kalman_filter(df, 'PLIE', 'PLIE_kalman', 
                                     self.kalman_params['plie_q'], 
                                     self.kalman_params['plie_r'])
        
        # Step 5: Resample to 10-minute frequency
        self.logger.info("Step 5: Resampling to 10-minute frequency...")
        df = self.resample_to_10min(df)
        
        # Step 6: Calculate PLIE_real
        self.logger.info("Step 6: Calculating PLIE_real...")
        df = self.calculate_plie_real(df)
        
        # Step 7: Apply Kalman filtering to PLIE_real
        self.logger.info("Step 7: Applying Kalman filtering to PLIE_real...")
        df = self.apply_kalman_filter(df, 'PLIE_real', 'PLIE_real_kalman',
                                     self.kalman_params['real_q'],
                                     self.kalman_params['real_r'])
        
        # Step 8: Calculate differences
        self.logger.info("Step 8: Calculating PLIE differences...")
        df = self.calculate_plie_diff(df)
        
        # Step 9: Apply Kalman filtering to differences
        self.logger.info("Step 9: Applying Kalman filtering to differences...")
        df = self.apply_kalman_filter(df, 'PLIE_diff', 'PLIE_diff_kalman',
                                     self.kalman_params['diff_q'],
                                     self.kalman_params['diff_r'])
        
        # Step 10: Calculate PLIE levels
        self.logger.info("Step 10: Calculating PLIE levels...")
        df = self.calculate_plie_levels(df)
        
        # Final processing
        result_columns = [
            'PLIE_real', 'PLIE', 'PLIE_kalman', 'PLIE_real_kalman',
            'PLIE_diff_kalman', 'plie_level', 'P_eff_L', 'P_eff_S',
            'NetP_eff', 'TotalP_eff', 'NetP_eff_Bin', 'TotalP_eff_Bin',
            'CompositeState', 'Future_Return', 'PLIE_diff'
        ]
        
        df = self.postprocess(df)
        self.log_calculation_end(df, result_columns)
        
        return df
    
    def calculate_effective_pressure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate nonlinear effective liquidation pressure (P_eff)
        
        This implements the effective pressure calculation from the notebook,
        applying quantile-based weighting to liquidation data.
        """
        data = df.copy()
        
        def get_eff_pressure(liq_series, window):
            """Apply effective pressure calculation with quantile weighting"""
            # Smooth with rolling window (center=True for causal filtering)
            liq_smooth = liq_series.rolling(
                window=self.liq_window, 
                center=True, 
                min_periods=1
            ).mean()
            
            # Calculate rolling quantiles
            q_low = liq_smooth.rolling(
                window=window, 
                min_periods=window//2
            ).quantile(0.15)
            q_high = liq_smooth.rolling(
                window=window, 
                min_periods=window//2
            ).quantile(0.85)
            
            # Apply nonlinear weighting
            weights = np.select([
                liq_smooth < q_low,
                liq_smooth >= q_high
            ], [0.95, 1.05], default=1.0)
            
            return liq_smooth * weights
        
        # Calculate effective pressures for long and short liquidations
        data['P_eff_L'] = get_eff_pressure(data['fll_cwt_kf'], self.liq_hist_window)
        data['P_eff_S'] = get_eff_pressure(data['fsl_cwt_kf'], self.liq_hist_window)
        
        # Calculate net and total effective pressures
        data['NetP_eff'] = data['P_eff_S'] - data['P_eff_L']
        data['TotalP_eff'] = data['P_eff_S'] + data['P_eff_L']
        
        return data
    
    def create_composite_states(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create composite market states using rolling quantile binning
        
        This creates the market state classification system used for
        the lookup table approach.
        """
        data = df.copy()
        
        # Rolling quantile functions
        def rolling_qcut_netp_numeric(series):
            """5-bin quantile cut for NetP_eff"""
            return pd.qcut(series, 5, labels=False, duplicates='drop').iloc[-1]
        
        def rolling_qcut_totalp_numeric(series):
            """3-bin quantile cut for TotalP_eff"""
            return pd.qcut(series, 3, labels=False, duplicates='drop').iloc[-1]
        
        # Rolling window parameters
        window_size = 365 * 24  # 1 year in hours
        min_periods = int(window_size * 0.1)
        
        # Apply rolling quantile binning
        data['NetP_eff_Bin_numeric'] = data['NetP_eff'].rolling(
            window=window_size, 
            min_periods=min_periods
        ).apply(rolling_qcut_netp_numeric, raw=False)
        
        data['TotalP_eff_Bin_numeric'] = data['TotalP_eff'].rolling(
            window=window_size, 
            min_periods=min_periods
        ).apply(rolling_qcut_totalp_numeric, raw=False)
        
        # Map numeric bins to string labels
        netp_labels = ['S_Strong', 'S_Mod', 'Bal', 'B_Mod', 'B_Strong']
        totalp_labels = ['Low', 'Mid', 'High']
        
        data['NetP_eff_Bin'] = data['NetP_eff_Bin_numeric'].map({
            i: label for i, label in enumerate(netp_labels)
        })
        data['TotalP_eff_Bin'] = data['TotalP_eff_Bin_numeric'].map({
            i: label for i, label in enumerate(totalp_labels)
        })
        
        # Create composite state
        data['CompositeState'] = (
            data['NetP_eff_Bin'].astype(str) + '_' + 
            data['TotalP_eff_Bin'].astype(str)
        )
        
        # Clean up intermediate columns
        data.drop(['NetP_eff_Bin_numeric', 'TotalP_eff_Bin_numeric'], 
                  axis=1, inplace=True)
        
        return data
    
    def build_lookup_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build conditional relative price response lookup table (LUT)
        
        This creates the lookup table that maps composite states to
        expected price responses, implementing the core PLIE methodology.
        """
        data = df.copy()
        
        # Calculate future returns (price impact)
        data['Future_Return'] = np.log(
            data['price'] / data['price'].shift(self.price_window)
        )
        
        # Parameters for rolling LUT
        window_size = 365 * 24  # 1 year
        min_samples_for_lut = self.min_samples_for_lut
        min_periods = int(window_size * 0.25)
        
        self.logger.info("Building rolling lookup tables...")
        
        # Build rolling LUT
        lut_results = []
        for i in tqdm(range(len(data))):
            if i < min_periods - 1:
                lut_results.append(np.nan)
                continue
            
            # Define window
            start_index = max(0, i - window_size + 1)
            window = data.iloc[start_index : i + 1]
            
            # Calculate state statistics
            state_stats = window.groupby('CompositeState')['Future_Return'].agg([
                'mean', 'count'
            ])
            
            # Filter for reliable states
            reliable_states = state_stats[
                state_stats['count'] >= min_samples_for_lut
            ]
            
            # Create LUT dictionary
            lut_for_window = reliable_states['mean'].to_dict()
            lut_results.append(lut_for_window)
        
        data['lut_plie'] = lut_results
        
        # Calculate PLIE values using LUT
        self.logger.info("Calculating PLIE values from lookup table...")
        data['PLIE'] = [
            lut.get(state, np.nan) if isinstance(lut, dict) else np.nan
            for state, lut in zip(data['CompositeState'], data['lut_plie'])
        ]
        
        return data
    
    def apply_kalman_filter(self, df: pd.DataFrame, target_column: str, 
                          output_column: str, process_noise: float, 
                          measurement_noise: float) -> pd.DataFrame:
        """
        Apply Kalman filtering to smooth time series data
        
        Args:
            df: Input DataFrame
            target_column: Column to filter
            output_column: Output column name
            process_noise: Process noise variance (Q)
            measurement_noise: Measurement noise variance (R)
        """
        if target_column not in df.columns:
            self.logger.warning(f"Column {target_column} not found, skipping Kalman filter")
            return df
        
        observations = df[target_column].values
        
        # Handle NaN values using masked arrays
        masked_observations = np.ma.masked_invalid(observations)
        
        # Determine initial state mean
        first_valid_idx = df[target_column].first_valid_index()
        if first_valid_idx is None:
            self.logger.warning(f"No valid data in {target_column}")
            df[output_column] = np.nan
            return df
        
        initial_mean = df.loc[first_valid_idx, target_column]
        
        # Define Kalman Filter
        kf = KalmanFilter(
            transition_matrices=[[1]],
            observation_matrices=[[1]],
            transition_covariance=[[process_noise]],
            observation_covariance=[[measurement_noise]],
            initial_state_mean=[initial_mean],
            initial_state_covariance=[[self.kalman_params['p0']]]
        )
        
        # Apply filter
        try:
            state_means, state_covariances = kf.filter(masked_observations)
            df[output_column] = state_means.flatten()
        except Exception as e:
            self.logger.error(f"Kalman filtering failed for {target_column}: {e}")
            df[output_column] = df[target_column]  # Fallback to original
        
        return df
    
    def resample_to_10min(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resample data to 10-minute frequency with spline interpolation for price
        
        This upsamples the hourly data to 10-minute intervals, applying smooth
        spline interpolation for price and forward-filling for other features.
        """
        data = df.copy()
        
        # Ensure datetime index
        data = self.set_datetime_index(data, 'time')
        
        # Forward-fill all columns to 10-minute frequency
        data_resampled = data.resample('10min').ffill()
        
        # Apply spline interpolation to price column
        if 'price' in data.columns:
            price_interpolated = data['price'].resample('10min').interpolate(
                method='spline', order=3
            )
            data_resampled['price'] = price_interpolated
        
        # Reset index to have time as column
        data_resampled.reset_index(inplace=True)
        
        return data_resampled
    
    def calculate_plie_real(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate PLIE_real (actual price impact) for 10-minute data
        
        This calculates the real price changes that correspond to the
        PLIE predictions, allowing for comparison and difference calculation.
        """
        data = df.copy()
        
        # Calculate real price impact over the same window as PLIE prediction
        # Multiply by 6 to convert hourly window to 10-minute periods
        data['PLIE_real'] = np.log(
            data['price'] / data['price'].shift(self.price_window * 6)
        )
        
        return data
    
    def calculate_plie_diff(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate difference between real and predicted PLIE"""
        data = df.copy()
        
        if 'PLIE_real' in data.columns and 'PLIE' in data.columns:
            data['PLIE_diff'] = data['PLIE_real'] - data['PLIE']
        else:
            data['PLIE_diff'] = np.nan
        
        return data
    
    def calculate_plie_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate PLIE signal levels (-2, -1, 0, 1, 2)
        
        This implements the signal level calculation from the notebook,
        using quantile-based thresholds and trend analysis.
        """
        if 'PLIE_kalman' not in df.columns:
            self.logger.warning("PLIE_kalman not found, cannot calculate levels")
            df['plie_level'] = 0
            return df
        
        data = df.copy()
        data['plie_level'] = 0
        
        # Calculate trend (beta) for PLIE_kalman
        smooth_window = 6
        data = self.cal_beta(data, 'PLIE_kalman', 'beta_plie', smooth_window)
        
        # Calculate quantiles for thresholds
        plie_col = data['PLIE_kalman']
        q10 = plie_col.quantile(0.1)
        q15 = plie_col.quantile(0.15)
        q25 = plie_col.quantile(0.25)
        q75 = plie_col.quantile(0.75)
        q85 = plie_col.quantile(0.85)
        q90 = plie_col.quantile(0.9)
        
        # Apply level assignment logic
        def assign_level(row):
            plie_val = row['PLIE_kalman']
            beta_val = row['beta_plie']
            
            # Extreme negative levels
            if plie_val <= q10 or (plie_val <= q15 and beta_val <= 0):
                return -2
            # Extreme positive levels  
            elif plie_val > q90 or (plie_val >= q85 and beta_val >= 0):
                return 2
            # Moderate negative
            elif plie_val <= q25:
                return -1
            # Moderate positive
            elif plie_val >= q75:
                return 1
            # Neutral
            else:
                return 0
        
        data['plie_level'] = data.apply(assign_level, axis=1)
        
        # Clean up temporary column
        data.drop(['beta_plie'], axis=1, inplace=True)
        
        return data
    
    def cal_beta(self, df: pd.DataFrame, col: str, col_new: str, N: int) -> pd.DataFrame:
        """
        Calculate rolling beta (slope) for trend analysis
        
        This is a helper method that calculates the rolling regression slope
        for trend detection, used in the PLIE level calculation.
        """
        data = df.copy()
        data['time_idx'] = np.arange(len(data))
        
        def rolling_beta(y, x, window):
            betas = np.full(len(y), np.nan)
            
            for i in range(window, len(y) + 1):
                y_window = y[i-window:i]
                x_window = x[i-window:i]
                
                # Skip windows with missing values
                if np.isnan(y_window).any() or np.isnan(x_window).any():
                    continue
                
                # Add constant for regression
                X = sm.add_constant(x_window)
                
                try:
                    # Fit regression model
                    model = sm.OLS(y_window, X).fit()
                    # Extract slope coefficient
                    betas[i-1] = model.params[1]
                except:
                    # Handle numerical issues
                    pass
            
            return betas
        
        # Calculate rolling beta
        y = data[col].values
        x = data['time_idx'].values
        data[col_new] = rolling_beta(y, x, N)
        
        # Clean up temporary column
        data.drop(['time_idx'], axis=1, inplace=True)
        
        return data
    
    def set_datetime_index(self, df: pd.DataFrame, time_column: str = 'time') -> pd.DataFrame:
        """
        Ensure DataFrame has proper datetime index
        
        Args:
            df: Input DataFrame
            time_column: Name of time column
            
        Returns:
            DataFrame with datetime index
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            if time_column in df.columns:
                df[time_column] = pd.to_datetime(df[time_column])
                df = df.set_index(time_column)
            else:
                raise ValueError(f"Time column '{time_column}' not found")
        
        return df


# Utility functions for PLIE feature support

def set_datetime_index(df: pd.DataFrame, time_column: str = 'time') -> pd.DataFrame:
    """
    Helper function to set datetime index (matches notebook implementation)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        if time_column in df.columns:
            df[time_column] = pd.to_datetime(df[time_column])
            df = df.set_index(time_column)
        else:
            raise ValueError(f"Column '{time_column}' not found in DataFrame")
    return df


def kalman_filter_time_series(df: pd.DataFrame,
                            target_column: str,
                            process_noise_variance: float,
                            measurement_noise_variance: float,
                            initial_state_covariance_scalar: float = 1.0,
                            initial_state_mean_scalar: float = None) -> pd.DataFrame:
    """
    Standalone Kalman filter function (matches notebook implementation)
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
    
    observations = df[target_column].values
    masked_observations = np.ma.masked_invalid(observations)
    
    # Determine initial state mean
    if initial_state_mean_scalar is None:
        first_valid_idx = df[target_column].first_valid_index()
        if first_valid_idx is None:
            raise ValueError(f"Target column '{target_column}' contains all NaNs.")
        initial_mean = df.loc[first_valid_idx, target_column]
    else:
        initial_mean = initial_state_mean_scalar
    
    # Define Kalman Filter
    kf = KalmanFilter(
        transition_matrices=[[1]],
        observation_matrices=[[1]],
        transition_covariance=[[process_noise_variance]],
        observation_covariance=[[measurement_noise_variance]],
        initial_state_mean=[initial_mean],
        initial_state_covariance=[[initial_state_covariance_scalar]]
    )
    
    # Apply filter
    state_means, state_covariances = kf.filter(masked_observations)
    
    # Create results DataFrame
    df_result = df.copy()
    df_result[f'{target_column}_kalman'] = state_means.flatten()
    
    return df_result


class PLIEDataCombiner:
    """
    Combine 10-minute price with hourly liquidation features from btc_features_rpn
    and store as btc_10min_liquidation for PLIE processing.

    - Reads `price` at 10-minute frequency from `btc_price_10min`
    - Reads `fll_cwt_kf`, `fsl_cwt_kf` from `btc_features_rpn`
    - Aligns on time by forward-filling hourly liquidation features to 10-minute grid
    - Outputs a DataFrame with columns: ['time','price','fll_cwt_kf','fsl_cwt_kf']
    - Provides method to store results in `btc_10min_liquidation`
    """

    def __init__(self, db_manager: DatabaseManager, logger: Optional[logging.Logger] = None):
        self.db = db_manager
        self.logger = logger or logging.getLogger(__name__)

    def combine_data(self, start_time: Optional[datetime] = None,
                     end_time: Optional[datetime] = None) -> pd.DataFrame:
        """
        Load price and liquidation features and align them to 10-minute frequency.

        Args:
            start_time: Optional filter start time
            end_time: Optional filter end time

        Returns:
            DataFrame with ['time', 'price', 'fll_cwt_kf', 'fsl_cwt_kf'] at 10-minute frequency
        """
        try:
            # Load 10-minute price data
            price_query = "SELECT time, price FROM btc_price_10min ORDER BY time ASC"
            price_df = self.db.read_data(price_query)

            if price_df.empty:
                self.logger.warning("No data in btc_price_10min; run 10-min price downloader first.")
                return pd.DataFrame()

            # Load liquidation features (hourly) from RPN table
            liq_query = """
                SELECT time, fll_cwt_kf, fsl_cwt_kf
                FROM btc_features_rpn
                ORDER BY time ASC
            """
            liq_df = self.db.read_data(liq_query)

            if liq_df.empty:
                self.logger.warning("No liquidation features found in btc_features_rpn.")
                return pd.DataFrame()

            # Ensure datetime and set index
            price_df['time'] = pd.to_datetime(price_df['time'])
            liq_df['time'] = pd.to_datetime(liq_df['time'])
            price_df = price_df.set_index('time')
            liq_df = liq_df.set_index('time')

            # Optional slicing window on price grid (most granular)
            if start_time is not None:
                price_df = price_df[price_df.index >= pd.to_datetime(start_time)]
            if end_time is not None:
                price_df = price_df[price_df.index <= pd.to_datetime(end_time)]

            # Join and forward-fill liquidation columns to 10-minute grid
            combined = price_df.join(liq_df, how='left')
            combined[['fll_cwt_kf', 'fsl_cwt_kf']] = combined[['fll_cwt_kf', 'fsl_cwt_kf']].ffill()

            # Drop any rows still missing price
            combined = combined.dropna(subset=['price'])

            # Reset index to column
            combined = combined.reset_index()

            # Reorder/select columns
            cols = ['time', 'price', 'fll_cwt_kf', 'fsl_cwt_kf']
            combined = combined[cols]

            self.logger.info(f"Combined 10-min price with liquidation features: {len(combined)} rows")
            return combined

        except Exception as e:
            self.logger.error(f"Failed to combine 10-min price and liquidation data: {e}")
            return pd.DataFrame()

    def store_combined_data(self, df: pd.DataFrame) -> int:
        """
        Store combined data into `btc_10min_liquidation` table.

        Args:
            df: DataFrame from combine_data()

        Returns:
            Number of rows stored
        """
        if df is None or df.empty:
            self.logger.warning("No combined data to store.")
            return 0

        try:
            self.db.insert_dataframe(df, 'btc_10min_liquidation', conflict_resolution='update')
            self.logger.info(f"Stored {len(df)} rows into btc_10min_liquidation")
            return len(df)
        except Exception as e:
            self.logger.error(f"Failed to store btc_10min_liquidation: {e}")
            return 0

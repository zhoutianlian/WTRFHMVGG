"""
Data Quality Validation System
==============================

Comprehensive data validation for ensuring data integrity and quality
throughout the feature engineering pipeline.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from .logging_utils import get_logger


class ValidationLevel(Enum):
    """Severity levels for validation issues"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of data validation"""
    passed: bool
    level: ValidationLevel
    message: str
    details: Dict[str, Any]
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class DataQualityValidator:
    """Comprehensive data quality validation"""
    
    def __init__(self, logger=None):
        self.logger = logger or get_logger('data_validator')
        self.validation_results = []
        
    def validate_dataframe(self, df: pd.DataFrame, 
                          table_name: str,
                          validation_rules: Optional[Dict] = None) -> Tuple[bool, List[ValidationResult]]:
        """
        Perform comprehensive validation on a dataframe
        
        Args:
            df: DataFrame to validate
            table_name: Name of the table/feature being validated
            validation_rules: Optional custom validation rules
            
        Returns:
            Tuple of (overall_passed, list_of_validation_results)
        """
        
        self.logger.info(f"🔍 Validating data for {table_name}")
        results = []
        
        # 1. Check for empty dataframe
        empty_check = self._check_empty_dataframe(df, table_name)
        results.append(empty_check)
        
        if not empty_check.passed:
            return False, results
            
        # 2. Check for null values
        null_check = self._check_null_values(df, table_name)
        results.append(null_check)
        
        # 3. Check for duplicates
        duplicate_check = self._check_duplicates(df, table_name)
        results.append(duplicate_check)
        
        # 4. Check time gaps (if time column exists)
        if 'time' in df.columns or 'timestamp' in df.columns:
            time_gap_check = self._check_time_gaps(df, table_name)
            results.append(time_gap_check)
            
        # 5. Check for outliers
        outlier_check = self._detect_outliers(df, table_name)
        results.append(outlier_check)
        
        # 6. Check data ranges
        range_check = self._validate_ranges(df, table_name)
        results.append(range_check)
        
        # 7. Check data types
        type_check = self._check_data_types(df, table_name)
        results.append(type_check)
        
        # 8. Apply custom validation rules
        if validation_rules:
            for rule_name, rule_func in validation_rules.items():
                custom_result = self._apply_custom_rule(df, rule_name, rule_func, table_name)
                results.append(custom_result)
                
        # Determine overall pass/fail
        critical_errors = [r for r in results if r.level == ValidationLevel.CRITICAL]
        errors = [r for r in results if r.level == ValidationLevel.ERROR]
        warnings = [r for r in results if r.level == ValidationLevel.WARNING]
        
        overall_passed = len(critical_errors) == 0 and len(errors) == 0
        
        # Log summary
        self.logger.info(
            f"✅ Validation complete for {table_name}",
            passed=overall_passed,
            critical_errors=len(critical_errors),
            errors=len(errors),
            warnings=len(warnings),
            total_checks=len(results)
        )
        
        # Store results
        self.validation_results.extend(results)
        
        return overall_passed, results
        
    def _check_empty_dataframe(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Check if dataframe is empty"""
        if df.empty or len(df) == 0:
            return ValidationResult(
                passed=False,
                level=ValidationLevel.CRITICAL,
                message=f"DataFrame {table_name} is empty",
                details={'rows': 0, 'columns': len(df.columns)}
            )
            
        return ValidationResult(
            passed=True,
            level=ValidationLevel.INFO,
            message=f"DataFrame {table_name} has data",
            details={'rows': len(df), 'columns': len(df.columns)}
        )
        
    def _check_null_values(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Check for null values in dataframe"""
        null_counts = df.isnull().sum()
        total_nulls = null_counts.sum()
        null_percentage = (total_nulls / (len(df) * len(df.columns))) * 100
        
        # Get columns with nulls
        columns_with_nulls = null_counts[null_counts > 0].to_dict()
        
        if total_nulls == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"No null values in {table_name}",
                details={'total_nulls': 0}
            )
            
        # Determine severity
        if null_percentage > 50:
            level = ValidationLevel.ERROR
            passed = False
        elif null_percentage > 10:
            level = ValidationLevel.WARNING
            passed = True
        else:
            level = ValidationLevel.INFO
            passed = True
            
        return ValidationResult(
            passed=passed,
            level=level,
            message=f"Found {total_nulls:,} null values ({null_percentage:.2f}%) in {table_name}",
            details={
                'total_nulls': int(total_nulls),
                'null_percentage': null_percentage,
                'columns_with_nulls': columns_with_nulls
            }
        )
        
    def _check_duplicates(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Check for duplicate rows"""
        
        # Check for completely duplicate rows
        complete_duplicates = df.duplicated().sum()
        
        # Check for duplicates in time column if exists
        time_col = 'time' if 'time' in df.columns else 'timestamp' if 'timestamp' in df.columns else None
        time_duplicates = 0
        
        if time_col:
            time_duplicates = df[time_col].duplicated().sum()
            
        if complete_duplicates == 0 and time_duplicates == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"No duplicates found in {table_name}",
                details={'complete_duplicates': 0, 'time_duplicates': 0}
            )
            
        # Determine severity
        if time_duplicates > 0:
            level = ValidationLevel.ERROR
            passed = False
        elif complete_duplicates > len(df) * 0.1:  # More than 10% duplicates
            level = ValidationLevel.WARNING
            passed = True
        else:
            level = ValidationLevel.INFO
            passed = True
            
        return ValidationResult(
            passed=passed,
            level=level,
            message=f"Found duplicates in {table_name}",
            details={
                'complete_duplicates': int(complete_duplicates),
                'time_duplicates': int(time_duplicates),
                'duplicate_percentage': (complete_duplicates / len(df)) * 100
            }
        )
        
    def _check_time_gaps(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Check for gaps in time series data"""
        
        time_col = 'time' if 'time' in df.columns else 'timestamp'
        
        if time_col not in df.columns:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message="No time column to check",
                details={}
            )
            
        # Convert to datetime if needed
        df_sorted = df.sort_values(time_col).copy()
        df_sorted[time_col] = pd.to_datetime(df_sorted[time_col])
        
        # Calculate time differences
        time_diffs = df_sorted[time_col].diff()
        
        # Assume hourly data (1 hour expected frequency)
        expected_freq = pd.Timedelta(hours=1)
        
        # Find gaps (more than 1.5x expected frequency)
        gaps = time_diffs[time_diffs > expected_freq * 1.5]
        
        # Calculate statistics
        if len(gaps) == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"No time gaps found in {table_name}",
                details={'gaps_found': 0}
            )
            
        max_gap_hours = gaps.max().total_seconds() / 3600
        critical_gaps = len(gaps[gaps > expected_freq * 24])  # Gaps > 1 day
        
        # Determine severity
        if critical_gaps > 0:
            level = ValidationLevel.ERROR
            passed = False
        elif len(gaps) > len(df) * 0.05:  # More than 5% gaps
            level = ValidationLevel.WARNING
            passed = True
        else:
            level = ValidationLevel.INFO
            passed = True
            
        return ValidationResult(
            passed=passed,
            level=level,
            message=f"Found {len(gaps)} time gaps in {table_name}",
            details={
                'gaps_found': len(gaps),
                'max_gap_hours': max_gap_hours,
                'critical_gaps': critical_gaps,
                'gap_timestamps': gaps.index.tolist()[:10]  # First 10 gap locations
            }
        )
        
    def _detect_outliers(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Detect outliers in numerical columns"""
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_summary = {}
        total_outliers = 0
        
        for col in numeric_cols:
            if col in ['time', 'timestamp', 'id']:
                continue
                
            # Use IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 3 * IQR  # Use 3x IQR for extreme outliers
            upper_bound = Q3 + 3 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            
            if len(outliers) > 0:
                outlier_summary[col] = {
                    'count': len(outliers),
                    'percentage': (len(outliers) / len(df)) * 100,
                    'min': float(outliers[col].min()),
                    'max': float(outliers[col].max())
                }
                total_outliers += len(outliers)
                
        if total_outliers == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"No extreme outliers found in {table_name}",
                details={'total_outliers': 0}
            )
            
        # Determine severity
        outlier_percentage = (total_outliers / (len(df) * len(numeric_cols))) * 100
        
        if outlier_percentage > 5:
            level = ValidationLevel.WARNING
        else:
            level = ValidationLevel.INFO
            
        return ValidationResult(
            passed=True,  # Outliers are usually acceptable
            level=level,
            message=f"Found {total_outliers} outliers in {table_name}",
            details={
                'total_outliers': total_outliers,
                'outlier_percentage': outlier_percentage,
                'columns_with_outliers': outlier_summary
            }
        )
        
    def _validate_ranges(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Validate data ranges for known columns"""
        
        range_violations = []
        
        # Define expected ranges for common columns
        expected_ranges = {
            'price': (0, 1000000),  # BTC price should be positive and reasonable
            'risk_priority_number': (0, 100),  # RPN typically normalized to 0-100
            'bin_index': (0, 20),  # Bin indices typically 0-9 or similar
            'dominance': (-1, 1),  # Dominance typically -1 to 1
            'correlation': (-1, 1),  # Correlation coefficients
            'percentage': (0, 100),  # Any percentage column
            'probability': (0, 1)  # Any probability column
        }
        
        for col in df.columns:
            if col in expected_ranges:
                min_val, max_val = expected_ranges[col]
                violations = df[(df[col] < min_val) | (df[col] > max_val)]
                
                if len(violations) > 0:
                    range_violations.append({
                        'column': col,
                        'expected_range': (min_val, max_val),
                        'actual_range': (float(df[col].min()), float(df[col].max())),
                        'violations': len(violations)
                    })
                    
            # Check for any column ending with common suffixes
            elif col.endswith('_percentage') or col.endswith('_pct'):
                violations = df[(df[col] < 0) | (df[col] > 100)]
                if len(violations) > 0:
                    range_violations.append({
                        'column': col,
                        'expected_range': (0, 100),
                        'violations': len(violations)
                    })
                    
        if len(range_violations) == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"All values within expected ranges in {table_name}",
                details={'violations': []}
            )
            
        # Determine severity
        total_violations = sum(v['violations'] for v in range_violations)
        
        if total_violations > len(df) * 0.01:  # More than 1% violations
            level = ValidationLevel.ERROR
            passed = False
        else:
            level = ValidationLevel.WARNING
            passed = True
            
        return ValidationResult(
            passed=passed,
            level=level,
            message=f"Found {total_violations} range violations in {table_name}",
            details={
                'total_violations': total_violations,
                'violations_by_column': range_violations
            }
        )
        
    def _check_data_types(self, df: pd.DataFrame, table_name: str) -> ValidationResult:
        """Check if data types are appropriate"""
        
        type_issues = []
        
        for col in df.columns:
            # Check if numeric columns have correct type
            if any(keyword in col.lower() for keyword in ['price', 'volume', 'count', 'amount', 'value']):
                if not pd.api.types.is_numeric_dtype(df[col]):
                    type_issues.append({
                        'column': col,
                        'expected_type': 'numeric',
                        'actual_type': str(df[col].dtype)
                    })
                    
            # Check if time columns are datetime
            elif any(keyword in col.lower() for keyword in ['time', 'date', 'timestamp']):
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    type_issues.append({
                        'column': col,
                        'expected_type': 'datetime',
                        'actual_type': str(df[col].dtype)
                    })
                    
            # Check if categorical columns are appropriate type
            elif any(keyword in col.lower() for keyword in ['class', 'category', 'type', 'status']):
                unique_ratio = len(df[col].unique()) / len(df)
                if unique_ratio > 0.5 and pd.api.types.is_numeric_dtype(df[col]):
                    type_issues.append({
                        'column': col,
                        'issue': 'High cardinality for categorical column',
                        'unique_values': len(df[col].unique())
                    })
                    
        if len(type_issues) == 0:
            return ValidationResult(
                passed=True,
                level=ValidationLevel.INFO,
                message=f"All data types are appropriate in {table_name}",
                details={'issues': []}
            )
            
        return ValidationResult(
            passed=True,  # Type issues are usually warnings
            level=ValidationLevel.WARNING,
            message=f"Found {len(type_issues)} data type issues in {table_name}",
            details={'type_issues': type_issues}
        )
        
    def _apply_custom_rule(self, df: pd.DataFrame, rule_name: str, 
                          rule_func: callable, table_name: str) -> ValidationResult:
        """Apply a custom validation rule"""
        
        try:
            result = rule_func(df)
            
            if isinstance(result, bool):
                return ValidationResult(
                    passed=result,
                    level=ValidationLevel.INFO if result else ValidationLevel.ERROR,
                    message=f"Custom rule '{rule_name}' {'passed' if result else 'failed'} for {table_name}",
                    details={'rule_name': rule_name}
                )
            elif isinstance(result, ValidationResult):
                return result
            else:
                return ValidationResult(
                    passed=True,
                    level=ValidationLevel.INFO,
                    message=f"Custom rule '{rule_name}' executed for {table_name}",
                    details={'rule_name': rule_name, 'result': str(result)}
                )
                
        except Exception as e:
            return ValidationResult(
                passed=False,
                level=ValidationLevel.ERROR,
                message=f"Custom rule '{rule_name}' failed with error: {str(e)}",
                details={'rule_name': rule_name, 'error': str(e)}
            )
            
    def get_validation_summary(self) -> Dict:
        """Get summary of all validation results"""
        
        if not self.validation_results:
            return {'message': 'No validations performed'}
            
        summary = {
            'total_checks': len(self.validation_results),
            'passed': len([r for r in self.validation_results if r.passed]),
            'failed': len([r for r in self.validation_results if not r.passed]),
            'by_level': {
                'info': len([r for r in self.validation_results if r.level == ValidationLevel.INFO]),
                'warning': len([r for r in self.validation_results if r.level == ValidationLevel.WARNING]),
                'error': len([r for r in self.validation_results if r.level == ValidationLevel.ERROR]),
                'critical': len([r for r in self.validation_results if r.level == ValidationLevel.CRITICAL])
            },
            'critical_issues': [r.message for r in self.validation_results if r.level == ValidationLevel.CRITICAL],
            'error_issues': [r.message for r in self.validation_results if r.level == ValidationLevel.ERROR]
        }
        
        return summary


def validate_dataframe(df: pd.DataFrame, table_name: str = "data",
                      fail_on_warning: bool = False) -> Tuple[bool, Dict]:
    """
    Convenience function to validate a dataframe
    
    Args:
        df: DataFrame to validate
        table_name: Name for logging
        fail_on_warning: Whether warnings should cause validation to fail
        
    Returns:
        Tuple of (passed, summary_dict)
    """
    
    validator = DataQualityValidator()
    passed, results = validator.validate_dataframe(df, table_name)
    
    if fail_on_warning:
        warnings = [r for r in results if r.level == ValidationLevel.WARNING]
        if warnings:
            passed = False
            
    summary = validator.get_validation_summary()
    
    return passed, summary
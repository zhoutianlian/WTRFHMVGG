"""
Time Utilities for Dashboard
============================

Provides time range calculations and utilities for the time selector bar
and chart filtering functionality.
"""

from datetime import datetime, timedelta
from typing import Tuple, Dict, Any, Optional, Union
from enum import Enum
import pandas as pd

class TimeRange(Enum):
    """Predefined time ranges for the dashboard"""
    HOUR_1 = "1h"
    HOURS_4 = "4h" 
    DAY_1 = "1d"
    WEEK_1 = "1w"
    MONTH_1 = "1m"
    MONTHS_3 = "3m"
    YEAR_1 = "1y"
    ALL = "all"

class TimeRangeCalculator:
    """Handles time range calculations for the dashboard"""
    
    # Time range definitions in hours
    TIME_RANGES = {
        TimeRange.HOUR_1: 1,
        TimeRange.HOURS_4: 4,
        TimeRange.DAY_1: 24,
        TimeRange.WEEK_1: 24 * 7,
        TimeRange.MONTH_1: 24 * 30,
        TimeRange.MONTHS_3: 24 * 90,
        TimeRange.YEAR_1: 24 * 365,
        TimeRange.ALL: None  # Special case for all data
    }
    
    @classmethod
    def get_time_range(cls, range_key: Union[str, TimeRange], 
                       end_time: Optional[datetime] = None) -> Tuple[Optional[datetime], datetime]:
        """
        Calculate start and end times for a given time range
        
        Args:
            range_key: Time range identifier
            end_time: End time (defaults to now)
            
        Returns:
            Tuple of (start_time, end_time)
        """
        if isinstance(range_key, str):
            try:
                range_key = TimeRange(range_key)
            except ValueError:
                raise ValueError(f"Invalid time range: {range_key}")
        
        if end_time is None:
            end_time = datetime.now()
        
        hours = cls.TIME_RANGES[range_key]
        if hours is None:  # ALL case
            return None, end_time
        
        start_time = end_time - timedelta(hours=hours)
        return start_time, end_time
    
    @classmethod
    def slider_value_to_range(cls, slider_value: float, 
                             full_data_range: Tuple[datetime, datetime]) -> Tuple[datetime, datetime]:
        """
        Convert slider value (0-100) to actual time range
        
        Args:
            slider_value: Slider position (0-100)
            full_data_range: Complete data time range
            
        Returns:
            Tuple of (start_time, end_time)
        """
        start_time, end_time = full_data_range
        total_duration = end_time - start_time
        
        # Slider value 100 = all data, 0 = most recent point only
        if slider_value >= 100:
            return start_time, end_time
        elif slider_value <= 0:
            return end_time, end_time
        
        # Calculate the portion of data to show
        duration_to_show = total_duration * (slider_value / 100.0)
        calculated_start = end_time - duration_to_show
        
        return calculated_start, end_time
    
    @classmethod
    def range_to_slider_value(cls, target_range: Tuple[datetime, datetime],
                             full_data_range: Tuple[datetime, datetime]) -> float:
        """
        Convert time range to slider value (0-100)
        
        Args:
            target_range: Target time range
            full_data_range: Complete data time range
            
        Returns:
            Slider value (0-100)
        """
        target_start, target_end = target_range
        full_start, full_end = full_data_range
        
        total_duration = full_end - full_start
        target_duration = target_end - target_start
        
        if total_duration.total_seconds() == 0:
            return 100.0
        
        ratio = target_duration.total_seconds() / total_duration.total_seconds()
        return min(100.0, max(0.0, ratio * 100.0))
    
    @classmethod
    def get_range_display_text(cls, time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, str]:
        """
        Get formatted display text for time range
        
        Args:
            time_range: Time range tuple
            
        Returns:
            Dictionary with start_date and end_date strings
        """
        start_time, end_time = time_range
        
        if start_time is None:
            return {
                'start_date': 'All Data',
                'end_date': end_time.strftime('%Y-%m-%d %H:%M')
            }
        
        return {
            'start_date': start_time.strftime('%Y-%m-%d %H:%M'),
            'end_date': end_time.strftime('%Y-%m-%d %H:%M')
        }
    
    @classmethod
    def get_sql_where_clause(cls, time_range: Tuple[Optional[datetime], datetime],
                            time_column: str = "timestamp") -> Tuple[str, Dict[str, Any]]:
        """
        Generate SQL WHERE clause for time filtering
        
        Args:
            time_range: Time range tuple
            time_column: Name of the timestamp column
            
        Returns:
            Tuple of (where_clause, parameters)
        """
        start_time, end_time = time_range
        
        if start_time is None:
            return f"{time_column} <= :end_time", {'end_time': end_time}
        
        return (
            f"{time_column} >= :start_time AND {time_column} <= :end_time",
            {'start_time': start_time, 'end_time': end_time}
        )
    
    @classmethod
    def get_pandas_filter(cls, time_range: Tuple[Optional[datetime], datetime],
                         time_column: str = "timestamp") -> str:
        """
        Generate pandas query string for time filtering
        
        Args:
            time_range: Time range tuple
            time_column: Name of the timestamp column
            
        Returns:
            Pandas query string
        """
        start_time, end_time = time_range
        
        if start_time is None:
            return f"{time_column} <= '{end_time}'"
        
        return f"{time_column} >= '{start_time}' and {time_column} <= '{end_time}'"
    
    @classmethod
    def get_time_series_resample_rule(cls, time_range: Tuple[Optional[datetime], datetime]) -> str:
        """
        Get appropriate pandas resample rule based on time range duration
        
        Args:
            time_range: Time range tuple
            
        Returns:
            Pandas resample rule string
        """
        start_time, end_time = time_range
        
        if start_time is None:
            # For all data, use daily aggregation
            return 'D'
        
        duration = end_time - start_time
        hours = duration.total_seconds() / 3600
        
        # Choose appropriate aggregation based on duration
        if hours <= 24:      # 1 day or less
            return '5T'      # 5 minutes
        elif hours <= 168:   # 1 week or less
            return '1H'      # 1 hour
        elif hours <= 720:   # 1 month or less
            return '4H'      # 4 hours
        elif hours <= 2160:  # 3 months or less
            return 'D'       # Daily
        else:                # More than 3 months
            return 'W'       # Weekly

class TimeRangePresets:
    """Predefined time range configurations for the dashboard"""
    
    PRESETS = [
        {
            'key': '1h',
            'label': '1H',
            'description': '1 Hour',
            'hours': 1,
            'icon': '🕐'
        },
        {
            'key': '4h', 
            'label': '4H',
            'description': '4 Hours',
            'hours': 4,
            'icon': '🕓'
        },
        {
            'key': '1d',
            'label': '1D', 
            'description': '1 Day',
            'hours': 24,
            'icon': '📅'
        },
        {
            'key': '1w',
            'label': '1W',
            'description': '1 Week', 
            'hours': 24 * 7,
            'icon': '📊'
        },
        {
            'key': '1m',
            'label': '1M',
            'description': '1 Month',
            'hours': 24 * 30,
            'icon': '📈'
        },
        {
            'key': '3m',
            'label': '3M',
            'description': '3 Months',
            'hours': 24 * 90,
            'icon': '📉'
        },
        {
            'key': '1y',
            'label': '1Y',
            'description': '1 Year',
            'hours': 24 * 365,
            'icon': '📆'
        },
        {
            'key': 'all',
            'label': 'ALL',
            'description': 'All Data',
            'hours': None,
            'icon': '🌐',
            'default': True
        }
    ]
    
    @classmethod
    def get_preset_config(cls, key: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific preset"""
        for preset in cls.PRESETS:
            if preset['key'] == key:
                return preset
        return None
    
    @classmethod
    def get_default_preset(cls) -> Dict[str, Any]:
        """Get the default time range preset"""
        for preset in cls.PRESETS:
            if preset.get('default', False):
                return preset
        return cls.PRESETS[-1]  # Fallback to last preset
    
    @classmethod
    def get_preset_list(cls) -> list:
        """Get list of all presets for UI rendering"""
        return [
            {
                'key': p['key'],
                'label': p['label'], 
                'description': p['description'],
                'icon': p['icon'],
                'default': p.get('default', False)
            }
            for p in cls.PRESETS
        ]

def format_duration(duration: timedelta) -> str:
    """
    Format a duration for display
    
    Args:
        duration: Time duration
        
    Returns:
        Formatted duration string
    """
    total_seconds = int(duration.total_seconds())
    
    if total_seconds < 60:
        return f"{total_seconds}s"
    elif total_seconds < 3600:
        minutes = total_seconds // 60
        return f"{minutes}m"
    elif total_seconds < 86400:
        hours = total_seconds // 3600
        return f"{hours}h"
    else:
        days = total_seconds // 86400
        return f"{days}d"

def get_chart_title_with_range(base_title: str, time_range: Tuple[Optional[datetime], datetime]) -> str:
    """
    Generate chart title including time range information
    
    Args:
        base_title: Base chart title
        time_range: Time range tuple
        
    Returns:
        Enhanced title with time range
    """
    start_time, end_time = time_range
    
    if start_time is None:
        return f"{base_title} (All Data)"
    
    duration = end_time - start_time
    duration_str = format_duration(duration)
    
    return f"{base_title} ({duration_str})"
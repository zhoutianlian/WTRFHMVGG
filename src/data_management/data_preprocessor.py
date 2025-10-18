"""Preprocess raw market data into engineered features stored in PostgreSQL."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
import logging

import numpy as np
import pandas as pd

from .config_manager import ConfigManager
from .database_manager import DatabaseManager

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessResult:
    processed_rows: int
    time_range: tuple[datetime, datetime] | None


class DataPreprocessor:
    """Transforms raw price/liquidation data into analytical features."""

    def __init__(
        self,
        database: DatabaseManager,
        config: Optional[ConfigManager] = None,
        *,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.db = database
        self.config = config or ConfigManager()
        self.logger = logger or LOGGER
        self.window_hours = int(self.config.get("processing.batch_hours", 168))

    def run(
        self,
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        full_refresh: bool = False,
    ) -> PreprocessResult:
        if start is None and not full_refresh:
            latest = self.db.get_latest_timestamp("btc_processed_data")
            if latest:
                start = latest.astimezone(timezone.utc) - timedelta(hours=self.window_hours)
        if start is None:
            start = datetime.now(timezone.utc) - timedelta(days=30)
        if end is None:
            end = datetime.now(timezone.utc)

        self.logger.info("Loading raw data window %s → %s", start.isoformat(), end.isoformat())
        price = self.db.fetch_time_range("btc_price_data", start=start, end=end)
        liquidations = self.db.fetch_time_range("btc_liquidations", start=start, end=end)
        if price.empty or liquidations.empty:
            self.logger.warning("Insufficient raw data to build processed features")
            return PreprocessResult(processed_rows=0, time_range=None)

        merged = price.merge(liquidations, on="time", how="inner")
        if merged.empty:
            self.logger.warning("No overlapping timestamps between price and liquidations")
            return PreprocessResult(processed_rows=0, time_range=None)

        processed = self._compute_features(merged)
        if processed.empty:
            return PreprocessResult(processed_rows=0, time_range=None)

        processed["updated_at"] = datetime.now(timezone.utc)
        rows = self.db.insert_dataframe(
            processed,
            "btc_processed_data",
            conflict_columns=("time",),
            update_columns=("price_usd", "long_dom_zscore", "liquidation_delta", "liquidation_ratio", "updated_at"),
        )
        self.logger.info("Upserted %s processed rows", rows)
        return PreprocessResult(
            processed_rows=rows,
            time_range=(processed["time"].min(), processed["time"].max()),
        )

    # ------------------------------------------------------------------
    # derived metrics
    # ------------------------------------------------------------------
    def _compute_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = frame.sort_values("time").copy()
        df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
        df["long_liquidations_dominance"] = pd.to_numeric(df["long_liquidations_dominance"], errors="coerce")
        df["futures_long_liquidations"] = pd.to_numeric(df["futures_long_liquidations"], errors="coerce")
        df["futures_short_liquidations"] = pd.to_numeric(df["futures_short_liquidations"], errors="coerce")

        df.dropna(subset=["price_usd", "long_liquidations_dominance"], inplace=True)

        window = max(self.window_hours, 24)
        mean = df["long_liquidations_dominance"].rolling(window=window, min_periods=24, center=False).mean()
        std = df["long_liquidations_dominance"].rolling(window=window, min_periods=24, center=False).std()
        df["long_dom_zscore"] = (df["long_liquidations_dominance"] - mean) / std.replace(0, np.nan)
        df.loc[:, "long_dom_zscore"] = df["long_dom_zscore"].clip(-5, 5).fillna(0)

        df["liquidation_delta"] = df["futures_long_liquidations"].fillna(0) - df["futures_short_liquidations"].fillna(0)
        total = (
            df["futures_long_liquidations"].fillna(0)
            + df["futures_short_liquidations"].fillna(0)
        )
        df["liquidation_ratio"] = np.where(total > 0, df["futures_long_liquidations"].fillna(0) / total, 0.5)
        df["liquidation_ratio"] = df["liquidation_ratio"].clip(0, 1)

        output_columns = [
            "time",
            "price_usd",
            "long_dom_zscore",
            "liquidation_delta",
            "liquidation_ratio",
        ]
        return df[output_columns].dropna(subset=["time", "price_usd"])


__all__ = ["DataPreprocessor", "PreprocessResult"]

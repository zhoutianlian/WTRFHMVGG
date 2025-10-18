"""Standardized feature engineering pipeline implementation.

This module provides a production-focused implementation of the FHMV feature
engineering pipeline with a clear three-stage flow:

1. Download new market data from the Glassnode API.
2. Persist raw data into the database without alteration.
3. Read raw data, derive engineered features, and save the outputs into a
   dedicated feature store table.

The code is intentionally self-contained so the pipeline can be orchestrated
from a CLI script, a scheduler, or imported as a library.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os

from typing import Any, Dict, Iterable, List, Optional, Tuple, Mapping

import pandas as pd

from src.data_management.config_manager import ConfigManager, DatabaseConfig
from src.data_management.database_manager import DatabaseManager
from src.data_management.data_downloader import GlassnodeClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data fetcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlassnodeMetric:
    """Represents a single Glassnode API metric request."""

    endpoint: str
    column_name: str


class MarketDataFetcher:
    """Fetches market data series from Glassnode and merges on the timestamp."""

    def __init__(
        self,
        client: GlassnodeClient,
        asset: str,
        interval: str,
        *,
        metrics: Optional[Iterable[GlassnodeMetric]] = None,
    ) -> None:
        self._client = client
        self._asset = asset
        self._interval = interval
        self._metrics = list(metrics) if metrics is not None else [
            GlassnodeMetric("metrics/market/price_usd_close", "price_usd"),
            GlassnodeMetric(
                "metrics/derivatives/futures_liquidated_volume_long_relative",
                "long_liquidations_dominance",
            ),
            GlassnodeMetric(
                "metrics/derivatives/futures_liquidated_volume_long_sum",
                "futures_long_liquidations",
            ),
            GlassnodeMetric(
                "metrics/derivatives/futures_liquidated_volume_short_sum",
                "futures_short_liquidations",
            ),
        ]

    def fetch(self, start: Optional[datetime], end: datetime) -> pd.DataFrame:
        """Download metrics from Glassnode within the requested window."""

        merged: Optional[pd.DataFrame] = None

        for metric in self._metrics:
            frame = self._fetch_metric(metric, start, end)
            if frame.empty:
                raise RuntimeError(
                    f"Metric {metric.endpoint} returned no data for the requested window"
                )
            merged = frame if merged is None else merged.merge(frame, on="time", how="outer")

        output = merged.sort_values("time").reset_index(drop=True)
        logger.info("Downloaded %s rows of raw market data", len(output))
        return output

    def _fetch_metric(
        self,
        metric: GlassnodeMetric,
        start: Optional[datetime],
        end: datetime,
    ) -> pd.DataFrame:
        client = self._client
        client.reset_parameters()
        client.set_parameter("a", self._asset)
        client.set_parameter("u", int(end.replace(tzinfo=timezone.utc).timestamp()))
        client.set_parameter("i", self._interval)
        if start is not None:
            client.set_parameter("s", int(start.replace(tzinfo=timezone.utc).timestamp()))

        client.endpoint = metric.endpoint
        frame = client.get_dataframe()
        if frame is None or frame.empty:
            return pd.DataFrame(columns=["time", metric.column_name])

        frame = frame.rename(columns={"value": metric.column_name})
        frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_convert(None)
        return frame[["time", metric.column_name]]


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


class RawMarketDataWriter:
    """Persists raw market data into the database."""

    def __init__(self, db: DatabaseManager, table_name: str = "fe_market_data_raw") -> None:
        self._db = db
        self._table = table_name
        self._ensure_table()

    @property
    def table(self) -> str:
        return self._table

    def _ensure_table(self) -> None:
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {self._table} (
            time TIMESTAMP PRIMARY KEY,
            price_usd DOUBLE PRECISION NOT NULL,
            long_liquidations_dominance DOUBLE PRECISION,
            futures_long_liquidations DOUBLE PRECISION,
            futures_short_liquidations DOUBLE PRECISION,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_{self._table}_time ON {self._table}(time);
        """
        with self._db.get_cursor() as cursor:
            cursor.execute(ddl)

    def write(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            logger.warning("Attempted to write empty raw dataset to %s", self._table)
            return

        frame = frame.copy()
        frame["time"] = pd.to_datetime(frame["time"])
        self._db.insert_dataframe(frame, self._table, conflict_resolution="update")

    def get_latest_timestamp(self) -> Optional[datetime]:
        return self._db.get_latest_timestamp(self._table)

    def clear(self) -> None:
        with self._db.get_cursor() as cursor:
            cursor.execute(f"DELETE FROM {self._table}")


class FeatureStoreWriter:
    """Persists engineered features into the database."""

    FEATURE_COLUMNS: Tuple[str, ...] = (
        "price_usd",
        "price_return_1h",
        "price_return_24h",
        "price_volatility_24h",
        "price_volatility_168h",
        "price_ema_24h",
        "price_ema_168h",
        "price_drawdown_168h",
        "long_liquidations_dominance",
        "long_dominance_sma_24h",
        "long_dominance_sma_168h",
        "long_dominance_zscore_168h",
        "futures_long_liquidations",
        "futures_short_liquidations",
        "total_liquidations",
        "liquidation_imbalance",
        "liquidation_ratio",
        "liquidation_momentum_24h",
        "liquidation_volatility_168h",
    )

    def __init__(self, db: DatabaseManager, table_name: str = "fe_feature_store") -> None:
        self._db = db
        self._table = table_name
        self._ensure_table()

    @property
    def table(self) -> str:
        return self._table

    def _ensure_table(self) -> None:
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {self._table} (
            time TIMESTAMP PRIMARY KEY,
            price_usd DOUBLE PRECISION,
            price_return_1h DOUBLE PRECISION,
            price_return_24h DOUBLE PRECISION,
            price_volatility_24h DOUBLE PRECISION,
            price_volatility_168h DOUBLE PRECISION,
            price_ema_24h DOUBLE PRECISION,
            price_ema_168h DOUBLE PRECISION,
            price_drawdown_168h DOUBLE PRECISION,
            long_liquidations_dominance DOUBLE PRECISION,
            long_dominance_sma_24h DOUBLE PRECISION,
            long_dominance_sma_168h DOUBLE PRECISION,
            long_dominance_zscore_168h DOUBLE PRECISION,
            futures_long_liquidations DOUBLE PRECISION,
            futures_short_liquidations DOUBLE PRECISION,
            total_liquidations DOUBLE PRECISION,
            liquidation_imbalance DOUBLE PRECISION,
            liquidation_ratio DOUBLE PRECISION,
            liquidation_momentum_24h DOUBLE PRECISION,
            liquidation_volatility_168h DOUBLE PRECISION,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_{self._table}_time ON {self._table}(time);
        """
        with self._db.get_cursor() as cursor:
            cursor.execute(ddl)

    def write(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            logger.warning("Attempted to write empty feature dataset to %s", self._table)
            return

        frame = frame.copy()
        frame["time"] = pd.to_datetime(frame["time"])
        self._db.insert_dataframe(frame, self._table, conflict_resolution="update")

    def clear(self) -> None:
        with self._db.get_cursor() as cursor:
            cursor.execute(f"DELETE FROM {self._table}")


# ---------------------------------------------------------------------------
# Feature calculations
# ---------------------------------------------------------------------------


class FeatureCalculator:
    """Transforms raw market data into engineered features."""

    def __init__(self, volatility_windows: Tuple[int, int] = (24, 168)) -> None:
        self._short_window, self._long_window = volatility_windows

    def compute_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return raw

        df = raw.copy()
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time").sort_index()
        df = df.ffill()
        df = df.dropna(subset=["price_usd"])
        df = df.reset_index()

        df["price_return_1h"] = df["price_usd"].pct_change().fillna(0.0)
        df["price_return_24h"] = df["price_usd"].pct_change(24).fillna(0.0)

        df["price_volatility_24h"] = (
            df["price_return_1h"].rolling(window=self._short_window).std().fillna(0.0)
        )
        df["price_volatility_168h"] = (
            df["price_return_1h"].rolling(window=self._long_window).std().fillna(0.0)
        )

        df["price_ema_24h"] = df["price_usd"].ewm(span=self._short_window, adjust=False).mean()
        df["price_ema_168h"] = df["price_usd"].ewm(span=self._long_window, adjust=False).mean()

        rolling_max = df["price_usd"].rolling(window=self._long_window, min_periods=1).max()
        df["price_drawdown_168h"] = (df["price_usd"] / rolling_max) - 1.0

        df["total_liquidations"] = (
            df["futures_long_liquidations"] + df["futures_short_liquidations"]
        )
        df["liquidation_imbalance"] = (
            df["futures_long_liquidations"] - df["futures_short_liquidations"]
        )
        df["liquidation_ratio"] = df["futures_long_liquidations"] / (
            df["futures_short_liquidations"].replace(0, pd.NA)
        )
        df["liquidation_ratio"] = df["liquidation_ratio"].fillna(0.0).clip(-10, 10)

        df["long_dominance_sma_24h"] = (
            df["long_liquidations_dominance"].rolling(window=self._short_window).mean().fillna(0.0)
        )
        df["long_dominance_sma_168h"] = (
            df["long_liquidations_dominance"].rolling(window=self._long_window).mean().fillna(0.0)
        )

        dominance_roll = df["long_liquidations_dominance"].rolling(window=self._long_window)
        dominance_mean = dominance_roll.mean()
        dominance_std = dominance_roll.std().replace(0, pd.NA)
        df["long_dominance_zscore_168h"] = (
            (df["long_liquidations_dominance"] - dominance_mean) / dominance_std
        ).fillna(0.0).clip(-5, 5)

        df["liquidation_momentum_24h"] = (
            df["liquidation_imbalance"].diff(24).fillna(0.0)
        )
        df["liquidation_volatility_168h"] = (
            df["liquidation_imbalance"].rolling(window=self._long_window).std().fillna(0.0)
        )

        feature_columns = ["time", *FeatureStoreWriter.FEATURE_COLUMNS]
        return df[feature_columns]


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------


class FeatureEngineeringPipeline:
    """High-level orchestration of the standardized feature pipeline."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        *,
        logger_instance: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger_instance or logging.getLogger("feature_engineering_pipeline")
        self.config_manager = ConfigManager(config_path)
        if hasattr(self.config_manager, "update_from_env"):
            self.config_manager.update_from_env()  # type: ignore[attr-defined]
        elif hasattr(self.config_manager, "apply_environment_overrides"):
            self.config_manager.apply_environment_overrides()  # type: ignore[attr-defined]
        else:
            self._apply_env_overrides()

        db_config = self._resolve_database_config()
        self.db = DatabaseManager(db_config)

        glassnode_cfg = self._resolve_glassnode_config()
        api_key = glassnode_cfg.get("api_key")
        if not api_key:
            raise ValueError("Glassnode API key is required to run the pipeline")

        self.asset = glassnode_cfg.get("asset", "BTC")
        self.interval = glassnode_cfg.get("interval", "1h")

        self.raw_writer = RawMarketDataWriter(self.db)
        self.feature_writer = FeatureStoreWriter(self.db)

        self.fetcher = MarketDataFetcher(
            GlassnodeClient(api_key, self.logger),
            asset=self.asset,
            interval=self.interval,
        )

        self.calculator = FeatureCalculator()

        processing_cfg = self._resolve_processing_config()
        self.default_days_back = processing_cfg.get("default_days_back", 30)
        self.incremental_lookback_hours = processing_cfg.get("incremental_lookback_hours", 240)
        self.backfill_start = processing_cfg.get("backfill_start")

        self.logger.info(
            "Pipeline initialized (asset=%s, interval=%s, raw_table=%s, feature_table=%s)",
            self.asset,
            self.interval,
            self.raw_writer.table,
            self.feature_writer.table,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_incremental(self, *, end: Optional[datetime] = None) -> Dict[str, Any]:
        """Incrementally update the feature store with new data."""

        end_time = end or datetime.utcnow().replace(minute=0, second=0, microsecond=0)
        latest_raw = self.raw_writer.get_latest_timestamp()
        pre_raw_count = self.db.get_row_count(self.raw_writer.table)
        pre_feature_count = self.db.get_row_count(self.feature_writer.table)

        if latest_raw is None:
            self.logger.info(
                "Raw table empty; falling back to bootstrap covering %s days", self.default_days_back
            )
            start_time = end_time - timedelta(days=self.default_days_back)
            feature_start = None
        else:
            start_time = latest_raw - timedelta(hours=self.incremental_lookback_hours)
            feature_start = latest_raw + timedelta(hours=1)

        self.logger.info("Fetching market data between %s and %s", start_time, end_time)
        raw_batch = self.fetcher.fetch(start_time, end_time)
        if raw_batch.empty:
            self.logger.warning("No data returned from Glassnode; aborting incremental update")
            return {
                "raw_rows": 0,
                "raw_rows_added": 0,
                "raw_rows_total": pre_raw_count,
                "feature_rows": 0,
                "feature_rows_added": 0,
                "feature_rows_total": pre_feature_count,
                "feature_column_counts": {},
            }

        self.raw_writer.write(raw_batch)
        post_raw_count = self.db.get_row_count(self.raw_writer.table)
        raw_added = max(post_raw_count - pre_raw_count, 0)
        self.logger.info(
            "Raw table '%s': before=%s after=%s added=%s",
            self.raw_writer.table,
            pre_raw_count,
            post_raw_count,
            raw_added,
        )

        feature_frame = self.calculator.compute_features(raw_batch)
        if feature_start is not None:
            feature_frame = feature_frame[feature_frame["time"] >= feature_start]

        feature_summary = self._summarize_feature_batch(feature_frame)
        self._log_feature_summary(feature_summary, len(feature_frame))

        self.feature_writer.write(feature_frame)
        post_feature_count = self.db.get_row_count(self.feature_writer.table)
        feature_added_total = max(post_feature_count - pre_feature_count, 0)
        self.logger.info(
            "Incremental update complete (raw_rows=%s, feature_rows=%s)",
            len(raw_batch),
            len(feature_frame),
        )
        return {
            "raw_rows": len(raw_batch),
            "raw_rows_added": raw_added,
            "raw_rows_total": post_raw_count,
            "feature_rows": len(feature_frame),
            "feature_rows_added": feature_added_total,
            "feature_rows_total": post_feature_count,
            "feature_column_counts": feature_summary,
        }

    def run_backfill(self, *, purge_existing: bool = True) -> Dict[str, Any]:
        """Run a full historical backfill of the feature store."""

        end_time = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
        start_time = self._resolve_backfill_start(end_time)

        self.logger.info("Starting backfill from %s to %s", start_time, end_time)

        pre_raw_count = self.db.get_row_count(self.raw_writer.table)
        pre_feature_count = self.db.get_row_count(self.feature_writer.table)

        if purge_existing:
            self.logger.info("Purging existing raw and feature tables before backfill")
            self.raw_writer.clear()
            self.feature_writer.clear()
            pre_raw_count = 0
            pre_feature_count = 0

        raw_frame = self.fetcher.fetch(start_time, end_time)
        if raw_frame.empty:
            self.logger.warning("Backfill returned no records; nothing to persist")
            return {
                "raw_rows": 0,
                "raw_rows_added": 0,
                "raw_rows_total": pre_raw_count,
                "feature_rows": 0,
                "feature_rows_added": 0,
                "feature_rows_total": pre_feature_count,
                "feature_column_counts": {},
            }

        self.raw_writer.write(raw_frame)
        post_raw_count = self.db.get_row_count(self.raw_writer.table)
        raw_added = max(post_raw_count - pre_raw_count, 0)

        features = self.calculator.compute_features(raw_frame)
        feature_summary = self._summarize_feature_batch(features)
        self._log_feature_summary(feature_summary, len(features))

        self.feature_writer.write(features)
        post_feature_count = self.db.get_row_count(self.feature_writer.table)
        feature_added_total = max(post_feature_count - pre_feature_count, 0)

        self.logger.info(
            "Backfill complete (raw_rows=%s, feature_rows=%s)",
            len(raw_frame),
            len(features),
        )
        return {
            "raw_rows": len(raw_frame),
            "raw_rows_added": raw_added,
            "raw_rows_total": post_raw_count,
            "feature_rows": len(features),
            "feature_rows_added": feature_added_total,
            "feature_rows_total": post_feature_count,
            "feature_column_counts": feature_summary,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_backfill_start(self, end_time: datetime) -> Optional[datetime]:
        if not self.backfill_start:
            return None

        try:
            return datetime.fromisoformat(self.backfill_start.replace("Z", "+00:00"))
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.warning(
                "Invalid processing.backfill_start value '%s': %s. Falling back to full history.",
                self.backfill_start,
                exc,
            )
            return None

    def _summarize_feature_batch(self, frame: pd.DataFrame) -> Dict[str, int]:
        summary: Dict[str, int] = {}
        for column in FeatureStoreWriter.FEATURE_COLUMNS:
            if column in frame:
                summary[column] = int(frame[column].notna().sum())
            else:
                summary[column] = 0
        return summary

    def _log_feature_summary(self, summary: Dict[str, int], batch_rows: int) -> None:
        self.logger.info("Feature batch summary (%s rows)", batch_rows)
        for column, count in summary.items():
            self.logger.info("  %s: %s non-null records", column, count)

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides for configuration managers without helpers."""
        overrides = {
            "DB_HOST": "database.host",
            "DB_PORT": "database.port",
            "DB_NAME": "database.database",
            "DB_USER": "database.user",
            "DB_PASSWORD": "database.password",
            "DB_SSLMODE": "database.sslmode",
            "DB_CONNECT_TIMEOUT": "database.connect_timeout",
            "GLASSNODE_API_KEY": "services.glassnode.api_key",
            "GLASSNODE_BASE_URL": "services.glassnode.base_url",
        }

        for env_key, dotted_key in overrides.items():
            value = os.getenv(env_key)
            if value in (None, ""):
                continue
            if dotted_key.endswith("port") or dotted_key.endswith("connect_timeout"):
                try:
                    value = int(value)
                except ValueError:
                    self.logger.warning("Environment variable %s is not a valid integer", env_key)
                    continue
            self.config_manager.set(dotted_key, value)

    def _resolve_database_config(self) -> DatabaseConfig:
        if hasattr(self.config_manager, "database_config"):
            config = self.config_manager.database_config()  # type: ignore[attr-defined]
            if isinstance(config, DatabaseConfig):
                return config
        if hasattr(self.config_manager, "get_database_config"):
            config = self.config_manager.get_database_config()  # type: ignore[attr-defined]
            if isinstance(config, DatabaseConfig):
                return config
            if isinstance(config, Mapping):
                return DatabaseConfig.from_mapping(config)
        raw_conf = self.config_manager.get("database", {})
        if isinstance(raw_conf, DatabaseConfig):
            return raw_conf
        if isinstance(raw_conf, Mapping):
            return DatabaseConfig.from_mapping(raw_conf)
        raise TypeError("Database configuration is missing or invalid")

    def _resolve_glassnode_config(self) -> Dict[str, Any]:
        if hasattr(self.config_manager, "get_glassnode_config"):
            cfg = self.config_manager.get_glassnode_config()  # type: ignore[attr-defined]
            if isinstance(cfg, Mapping):
                return dict(cfg)
        services_cfg = self.config_manager.get("services", {}) or {}
        if isinstance(services_cfg, Mapping):
            glassnode_cfg = services_cfg.get("glassnode")
            if isinstance(glassnode_cfg, Mapping):
                return dict(glassnode_cfg)
        fallback = self.config_manager.get("glassnode", {})
        if isinstance(fallback, Mapping):
            return dict(fallback)
        return {}

    def _resolve_processing_config(self) -> Dict[str, Any]:
        if hasattr(self.config_manager, "get_processing_config"):
            cfg = self.config_manager.get_processing_config()  # type: ignore[attr-defined]
            if isinstance(cfg, Mapping):
                return dict(cfg)
        cfg = self.config_manager.get("processing", {})
        if isinstance(cfg, Mapping):
            return dict(cfg)
        return {}


__all__ = [
    "FeatureEngineeringPipeline",
    "FeatureCalculator",
    "FeatureStoreWriter",
    "GlassnodeMetric",
    "MarketDataFetcher",
    "RawMarketDataWriter",
]

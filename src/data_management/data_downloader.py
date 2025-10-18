"""Market data ingestion utilities built around the Glassnode HTTP API."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping, Optional
import logging
import time

import pandas as pd
import requests

from .config_manager import ConfigManager
from .database_manager import DatabaseManager

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricDefinition:
    endpoint: str
    column: str
    interval: str = "1h"


METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition("metrics/market/price_usd_close", "price_usd"),
    MetricDefinition("metrics/derivatives/futures_liquidated_volume_long_relative", "long_liquidations_dominance"),
    MetricDefinition("metrics/derivatives/futures_liquidated_volume_long_sum", "futures_long_liquidations"),
    MetricDefinition("metrics/derivatives/futures_liquidated_volume_short_sum", "futures_short_liquidations"),
)


class GlassnodeClient:
    """Lightweight HTTP client with rate limiting for Glassnode."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.glassnode.com/v1/",
        *,
        request_interval_seconds: float = 6.0,
        timeout_seconds: float = 30.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        if not api_key:
            raise ValueError("Glassnode API key is required")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout_seconds = timeout_seconds
        self.request_interval_seconds = request_interval_seconds
        self._last_request: float = 0.0
        self._session = session or requests.Session()

    def _throttle(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_request
        wait_for = self.request_interval_seconds - elapsed
        if wait_for > 0:
            time.sleep(wait_for)
        self._last_request = time.monotonic()

    def fetch_metric(
        self,
        metric: MetricDefinition,
        *,
        asset: str = "BTC",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        params: dict[str, str] = {"a": asset, "i": metric.interval, "api_key": self.api_key}
        if start:
            params["s"] = str(int(start.replace(tzinfo=timezone.utc).timestamp()))
        if end:
            params["u"] = str(int(end.replace(tzinfo=timezone.utc).timestamp()))

        self._throttle()
        response = self._session.get(
            f"{self.base_url}{metric.endpoint}", params=params, timeout=self.timeout_seconds
        )
        response.raise_for_status()
        payload = response.json()
        if not payload:
            return pd.DataFrame(columns=["time", metric.column])

        frame = pd.DataFrame(payload)
        if not {"t", "v"}.issubset(frame.columns):
            raise ValueError(f"Unexpected payload columns: {frame.columns.tolist()}")
        frame["time"] = pd.to_datetime(frame["t"], unit="s", utc=True)
        frame[metric.column] = pd.to_numeric(frame["v"], errors="coerce")
        frame = frame[["time", metric.column]].dropna()
        frame.sort_values("time", inplace=True)
        return frame


@dataclass
class DownloadSummary:
    dataset: str
    status: str
    rows: int = 0
    error: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def as_dict(self) -> Mapping[str, object]:
        return {
            "dataset": self.dataset,
            "status": self.status,
            "rows": self.rows,
            "error": self.error,
            "started_at": self.started_at.isoformat(),
        }


class BTCDataDownloader:
    """Coordinates market downloads and database ingestion."""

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

        services = self.config.get("services.glassnode", {}) or {}
        api_key = services.get("api_key", "")
        base_url = services.get("base_url", "https://api.glassnode.com/v1/")
        interval_seconds = float(services.get("request_interval_seconds", 6))
        timeout_seconds = float(services.get("timeout_seconds", 30))

        self.client = GlassnodeClient(
            api_key=api_key,
            base_url=base_url,
            request_interval_seconds=interval_seconds,
            timeout_seconds=timeout_seconds,
        )

    # ------------------------------------------------------------------
    # public orchestration
    # ------------------------------------------------------------------
    def sync_hourly_market_data(
        self,
        *,
        full_refresh: bool = False,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        asset: str = "BTC",
    ) -> DownloadSummary:
        summary = DownloadSummary(dataset=f"glassnode:{asset.lower()}", status="started")
        started_at = datetime.now(timezone.utc)
        try:
            target_start = self._resolve_start_timestamp(full_refresh, start)
            target_end = end or datetime.now(timezone.utc)
            self.logger.info(
                "Downloading Glassnode metrics from %s to %s",
                target_start.isoformat(),
                target_end.isoformat(),
            )

            frames = [
                self.client.fetch_metric(metric, asset=asset, start=target_start, end=target_end)
                for metric in METRICS
            ]
            merged = self._merge_metrics(frames)
            if merged.empty:
                self.logger.warning("No records returned from Glassnode")
                summary.status = "empty"
                self.db.log_download(
                    summary.dataset,
                    status="empty",
                    row_count=0,
                    started_at=started_at,
                )
                return summary

            self._persist_price_data(merged[["time", "price_usd"]])
            self._persist_liquidations(merged)

            summary.rows = len(merged)
            summary.status = "success"
            self.db.log_download(
                summary.dataset,
                status="success",
                row_count=summary.rows,
                started_at=started_at,
                metadata={"full_refresh": full_refresh},
            )
            self.logger.info("Stored %s hourly rows", summary.rows)
            return summary
        except Exception as exc:  # pragma: no cover - logged for operators
            self.logger.exception("Glassnode download failed: %s", exc)
            summary.status = "failed"
            summary.error = str(exc)
            self.db.log_download(
                summary.dataset,
                status="failed",
                row_count=summary.rows,
                error_message=summary.error,
                started_at=started_at,
            )
            return summary

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _resolve_start_timestamp(self, full_refresh: bool, explicit_start: Optional[datetime]) -> datetime:
        if explicit_start:
            return explicit_start.astimezone(timezone.utc)

        if full_refresh:
            max_days = int(self.config.get("processing.max_backfill_days", 365))
            return datetime.now(timezone.utc) - timedelta(days=max_days)

        latest = self.db.get_latest_timestamp("btc_price_data")
        if latest:
            return latest.astimezone(timezone.utc) + timedelta(hours=1)

        return datetime.now(timezone.utc) - timedelta(days=30)

    @staticmethod
    def _merge_metrics(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
        dataframes = list(frames)
        if not dataframes:
            return pd.DataFrame()
        merged = dataframes[0]
        for frame in dataframes[1:]:
            merged = merged.merge(frame, on="time", how="outer")
        merged.sort_values("time", inplace=True)
        merged.drop_duplicates(subset=["time"], inplace=True)
        merged.ffill(inplace=True)
        merged.dropna(inplace=True)
        return merged

    def _persist_price_data(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        frame = frame.copy()
        frame["updated_at"] = datetime.now(timezone.utc)
        self.db.insert_dataframe(
            frame,
            "btc_price_data",
            conflict_columns=("time",),
            update_columns=("price_usd", "updated_at"),
        )

    def _persist_liquidations(self, frame: pd.DataFrame) -> None:
        columns = [
            "time",
            "long_liquidations_dominance",
            "futures_long_liquidations",
            "futures_short_liquidations",
        ]
        liq = frame[columns].copy()
        liq["updated_at"] = datetime.now(timezone.utc)
        self.db.insert_dataframe(
            liq,
            "btc_liquidations",
            conflict_columns=("time",),
            update_columns=(
                "long_liquidations_dominance",
                "futures_long_liquidations",
                "futures_short_liquidations",
                "updated_at",
            ),
        )


__all__ = ["BTCDataDownloader", "GlassnodeClient", "MetricDefinition", "DownloadSummary"]

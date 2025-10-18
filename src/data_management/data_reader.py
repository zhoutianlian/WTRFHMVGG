"""Read-side helpers for analytical workloads against the FHMV database."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
import logging

import pandas as pd
from psycopg2 import sql

from .database_manager import DatabaseManager

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TableStatistics:
    table: str
    row_estimate: int
    pretty_size: str


class BTCDataReader:
    """Abstraction layer for pulling curated datasets from PostgreSQL."""

    def __init__(self, database: DatabaseManager, *, logger: Optional[logging.Logger] = None) -> None:
        self.db = database
        self.logger = logger or LOGGER

    # ------------------------------------------------------------------
    # raw tables
    # ------------------------------------------------------------------
    def hourly_price(self, *, start: Optional[datetime] = None, end: Optional[datetime] = None) -> pd.DataFrame:
        return self.db.fetch_time_range("btc_price_data", start=start, end=end, columns=("time", "price_usd"))

    def hourly_liquidations(
        self,
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        columns = (
            "time",
            "long_liquidations_dominance",
            "futures_long_liquidations",
            "futures_short_liquidations",
        )
        return self.db.fetch_time_range("btc_liquidations", start=start, end=end, columns=columns)

    def processed_features(
        self,
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        return self.db.fetch_time_range(
            "btc_processed_data",
            start=start,
            end=end,
            columns=(
                "time",
                "price_usd",
                "long_dom_zscore",
                "liquidation_delta",
                "liquidation_ratio",
            ),
        )

    # ------------------------------------------------------------------
    # combined views
    # ------------------------------------------------------------------
    def join_price_and_features(
        self,
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        price = self.hourly_price(start=start, end=end)
        features = self.processed_features(start=start, end=end)
        if price.empty:
            return features
        if features.empty:
            return price
        merged = price.merge(features, on="time", how="outer", suffixes=("", "_processed"))
        merged.sort_values("time", inplace=True)
        return merged

    def export_table(self, table: str, destination: Path, *, format: str = "csv") -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        statement = sql.SQL("SELECT * FROM {table} ORDER BY time").format(table=sql.Identifier(table))
        df = self.db.fetch_dataframe(statement)
        if df.empty:
            self.logger.warning("Table %s is empty; creating placeholder file", table)
        if format == "csv":
            df.to_csv(destination, index=False)
        elif format == "parquet":
            df.to_parquet(destination, index=False)
        elif format == "json":
            df.to_json(destination, orient="records", date_format="iso")
        else:
            raise ValueError(f"Unsupported export format: {format}")
        self.logger.info("Exported %s rows from %s to %s", len(df), table, destination)
        return destination

    # ------------------------------------------------------------------
    # statistics
    # ------------------------------------------------------------------
    def table_statistics(self, tables: Iterable[str]) -> list[TableStatistics]:
        sizes = {item.name: item for item in self.db.table_sizes(limit=100)}
        stats: list[TableStatistics] = []
        for table in tables:
            if table not in sizes:
                row = self.db.fetch_one(
                    sql.SQL("SELECT COUNT(*) AS row_count FROM {table}").format(table=sql.Identifier(table))
                )
                count = row["row_count"] if row else 0
                stats.append(TableStatistics(table=table, row_estimate=count, pretty_size="n/a"))
            else:
                info = sizes[table]
                stats.append(TableStatistics(table=table, row_estimate=info.row_estimate, pretty_size=info.pretty_size))
        return stats

    def latest_timestamp(self, table: str) -> Optional[datetime]:
        timestamp = self.db.get_latest_timestamp(table)
        if timestamp:
            return timestamp.astimezone(timezone.utc)
        return None


__all__ = ["BTCDataReader", "TableStatistics"]

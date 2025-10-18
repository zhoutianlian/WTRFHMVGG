"""High-level PostgreSQL management utilities for the FHMV platform."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Sequence
import io
import logging

import pandas as pd
import psycopg2
from psycopg2 import sql
from psycopg2.extras import Json, RealDictCursor, execute_batch
from psycopg2.pool import ThreadedConnectionPool

from .config_manager import DatabaseConfig

LOGGER = logging.getLogger(__name__)


DEFAULT_SCHEMA = """
CREATE TABLE IF NOT EXISTS btc_price_data (
    time           TIMESTAMPTZ PRIMARY KEY,
    price_usd      NUMERIC(20, 8) NOT NULL,
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_btc_price_data_time ON btc_price_data (time DESC);

CREATE TABLE IF NOT EXISTS btc_liquidations (
    time                           TIMESTAMPTZ PRIMARY KEY,
    long_liquidations_dominance    NUMERIC(12, 8),
    futures_long_liquidations      NUMERIC(20, 8),
    futures_short_liquidations     NUMERIC(20, 8),
    created_at                     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_btc_liquidations_time ON btc_liquidations (time DESC);

CREATE TABLE IF NOT EXISTS btc_processed_data (
    time               TIMESTAMPTZ PRIMARY KEY,
    price_usd          NUMERIC(20, 8) NOT NULL,
    long_dom_zscore    NUMERIC(18, 8),
    liquidation_delta  NUMERIC(18, 8),
    liquidation_ratio  NUMERIC(18, 8),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_btc_processed_data_time ON btc_processed_data (time DESC);

CREATE TABLE IF NOT EXISTS data_download_logs (
    id               BIGSERIAL PRIMARY KEY,
    dataset          TEXT NOT NULL,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at     TIMESTAMPTZ,
    row_count        INTEGER DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'running',
    error_message    TEXT,
    metadata         JSONB DEFAULT '{}'::JSONB
);
CREATE INDEX IF NOT EXISTS idx_data_download_logs_dataset ON data_download_logs (dataset, started_at DESC);

CREATE TABLE IF NOT EXISTS data_pipeline_audit (
    id          BIGSERIAL PRIMARY KEY,
    event_time  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    actor       TEXT,
    action      TEXT NOT NULL,
    metadata    JSONB DEFAULT '{}'::JSONB
);
"""


@dataclass(frozen=True)
class TableSize:
    name: str
    total_bytes: int
    pretty_size: str
    row_estimate: int


class DatabaseManager:
    """Thin wrapper around psycopg2 with batteries included."""

    def __init__(
        self,
        config: DatabaseConfig,
        *,
        min_connections: int = 1,
        max_connections: int = 10,
    ) -> None:
        self.config = config
        self._pool = ThreadedConnectionPool(
            minconn=min_connections,
            maxconn=max_connections,
            **config.as_connect_kwargs(),
        )
        LOGGER.debug("Database connection pool initialised (%s → %s)", min_connections, max_connections)

    # ------------------------------------------------------------------
    # context managers
    # ------------------------------------------------------------------
    @contextmanager
    def connection(self, *, autocommit: bool = False):
        conn = self._pool.getconn()
        try:
            conn.autocommit = autocommit
            yield conn
        finally:
            conn.autocommit = False
            self._pool.putconn(conn)

    @contextmanager
    def cursor(self, *, cursor_factory=RealDictCursor, autocommit: bool = False):
        with self.connection(autocommit=autocommit) as conn:
            cur = conn.cursor(cursor_factory=cursor_factory)
            try:
                yield cur
                if not autocommit:
                    conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()

    # ------------------------------------------------------------------
    # query helpers
    # ------------------------------------------------------------------
    def execute(self, statement: str | sql.SQL, params: Optional[Sequence[Any]] = None) -> None:
        with self.cursor() as cur:
            cur.execute(statement, params)

    def executemany(
        self,
        statement: str,
        param_sets: Iterable[Sequence[Any]],
        *,
        page_size: int = 1000,
    ) -> None:
        with self.cursor() as cur:
            execute_batch(cur, statement, list(param_sets), page_size=page_size)

    def fetch_one(self, statement: str | sql.SQL, params: Optional[Sequence[Any]] = None) -> Optional[Mapping[str, Any]]:
        with self.cursor() as cur:
            cur.execute(statement, params)
            return cur.fetchone()

    def fetch_all(self, statement: str | sql.SQL, params: Optional[Sequence[Any]] = None) -> list[Mapping[str, Any]]:
        with self.cursor() as cur:
            cur.execute(statement, params)
            return cur.fetchall()

    def fetch_dataframe(self, statement: str | sql.SQL, params: Optional[Sequence[Any]] = None) -> pd.DataFrame:
        with self.connection() as conn:
            query = statement.as_string(conn) if hasattr(statement, 'as_string') else statement
            return pd.read_sql(query, conn, params=params)

    def stream_query(
        self,
        statement: str,
        params: Optional[Sequence[Any]] = None,
        *,
        arraysize: int = 1000,
    ) -> Iterator[Mapping[str, Any]]:
        with self.cursor() as cur:
            cur.execute(statement, params)
            while True:
                rows = cur.fetchmany(arraysize)
                if not rows:
                    break
                for row in rows:
                    yield row

    # ------------------------------------------------------------------
    # bulk ingestion
    # ------------------------------------------------------------------
    def insert_dataframe(
        self,
        dataframe: pd.DataFrame,
        table: str,
        *,
        conflict_columns: Sequence[str] = ("time",),
        update_columns: Optional[Sequence[str]] = None,
        page_size: int = 1000,
    ) -> int:
        if dataframe.empty:
            LOGGER.info("No rows to insert into %s", table)
            return 0

        columns = list(dataframe.columns)
        values = [tuple(row) for row in dataframe.itertuples(index=False, name=None)]

        if update_columns is None:
            update_columns = [col for col in columns if col not in conflict_columns]

        placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in columns)
        column_identifiers = sql.SQL(", ").join(map(sql.Identifier, columns))
        conflict_target = sql.SQL(", ").join(map(sql.Identifier, conflict_columns))
        set_clause = sql.SQL(", ").join(
            sql.Composed([sql.Identifier(col), sql.SQL(" = EXCLUDED."), sql.Identifier(col)])
            for col in update_columns
        ) if update_columns else sql.SQL("")

        if conflict_columns and update_columns:
            query = sql.SQL(
                "INSERT INTO {table} ({columns}) VALUES ({placeholders}) "
                "ON CONFLICT ({conflict}) DO UPDATE SET {assignments}"
            ).format(
                table=sql.Identifier(table),
                columns=column_identifiers,
                placeholders=placeholders,
                conflict=conflict_target,
                assignments=set_clause,
            )
        elif conflict_columns:
            query = sql.SQL(
                "INSERT INTO {table} ({columns}) VALUES ({placeholders}) "
                "ON CONFLICT ({conflict}) DO NOTHING"
            ).format(
                table=sql.Identifier(table),
                columns=column_identifiers,
                placeholders=placeholders,
                conflict=conflict_target,
            )
        else:
            query = sql.SQL(
                "INSERT INTO {table} ({columns}) VALUES ({placeholders})"
            ).format(
                table=sql.Identifier(table),
                columns=column_identifiers,
                placeholders=placeholders,
            )

        with self.cursor() as cur:
            execute_batch(cur, query.as_string(cur), values, page_size=page_size)
        LOGGER.info("Inserted %s rows into %s", len(values), table)
        return len(values)

    def copy_from_dataframe(
        self,
        dataframe: pd.DataFrame,
        table: str,
        *,
        columns: Optional[Sequence[str]] = None,
        delimiter: str = ",",
    ) -> int:
        if dataframe.empty:
            LOGGER.info("No rows to copy into %s", table)
            return 0
        columns = list(columns or dataframe.columns)
        csv_buffer = io.StringIO()
        dataframe.to_csv(csv_buffer, index=False, header=False, sep=delimiter)
        csv_buffer.seek(0)
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.copy_from(csv_buffer, table, sep=delimiter, columns=columns)
            conn.commit()
        LOGGER.info("Bulk copied %s rows into %s", len(dataframe), table)
        return len(dataframe)

    # ------------------------------------------------------------------
    # schema & maintenance
    # ------------------------------------------------------------------
    def ensure_base_schema(self, ddl: str = DEFAULT_SCHEMA) -> None:
        LOGGER.info("Ensuring base schema is present")
        with self.cursor() as cur:
            cur.execute(ddl)

    def vacuum(self, table: Optional[str] = None, *, analyze: bool = True) -> None:
        command = "VACUUM"
        if analyze:
            command += " ANALYZE"
        if table:
            command += f" {table}"
        with self.cursor(autocommit=True) as cur:
            cur.execute(command)
        LOGGER.info("Executed %s", command)

    def cleanup_old_rows(self, table: str, *, older_than_days: int) -> int:
        statement = sql.SQL(
            "DELETE FROM {table} WHERE time < NOW() - %s::interval"
        ).format(table=sql.Identifier(table))
        interval_literal = f"{older_than_days} days"
        with self.cursor() as cur:
            cur.execute(statement, (interval_literal,))
            deleted = cur.rowcount
        LOGGER.info("Deleted %s records from %s", deleted, table)
        return deleted

    # ------------------------------------------------------------------
    # introspection & monitoring
    # ------------------------------------------------------------------
    def list_tables(self, *, schema: str = "public") -> list[str]:
        rows = self.fetch_all(
            """
            SELECT tablename
            FROM pg_catalog.pg_tables
            WHERE schemaname = %s
            ORDER BY tablename
            """,
            (schema,),
        )
        return [row["tablename"] for row in rows]

    def table_sizes(self, *, limit: int = 20, schema: str = "public") -> list[TableSize]:
        rows = self.fetch_all(
            """
            SELECT
                relname AS table_name,
                pg_total_relation_size(relid) AS total_bytes,
                pg_size_pretty(pg_total_relation_size(relid)) AS pretty_size,
                COALESCE(reltuples::BIGINT, 0) AS row_estimate
            FROM pg_catalog.pg_statio_user_tables
            WHERE schemaname = %s
            ORDER BY pg_total_relation_size(relid) DESC
            LIMIT %s
            """,
            (schema, limit),
        )
        return [TableSize(row["table_name"], row["total_bytes"], row["pretty_size"], row["row_estimate"]) for row in rows]

    def database_size(self) -> TableSize:
        row = self.fetch_one(
            """
            SELECT
                current_database() AS name,
                pg_database_size(current_database()) AS total_bytes,
                pg_size_pretty(pg_database_size(current_database())) AS pretty_size
            """
        )
        assert row is not None
        return TableSize(row["name"], row["total_bytes"], row["pretty_size"], -1)

    def active_connections(self) -> list[Mapping[str, Any]]:
        return self.fetch_all(
            """
            SELECT pid, usename, datname, client_addr, application_name, state, backend_start
            FROM pg_stat_activity
            WHERE datname = current_database()
            ORDER BY backend_start DESC
            """
        )

    def terminate_backend(self, pid: int) -> None:
        self.execute("SELECT pg_terminate_backend(%s)", (pid,))
        LOGGER.info("Requested termination of backend PID %s", pid)

    # ------------------------------------------------------------------
    # domain-specific helpers
    # ------------------------------------------------------------------
    def log_download(
        self,
        dataset: str,
        *,
        status: str,
        row_count: int = 0,
        error_message: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        started_at: Optional[datetime] = None,
    ) -> None:
        with self.cursor() as cur:
            cur.execute(
                """
                INSERT INTO data_download_logs (dataset, started_at, completed_at, row_count, status, error_message, metadata)
                VALUES (%s, %s, NOW(), %s, %s, %s, %s)
                """,
                (
                    dataset,
                    started_at or datetime.utcnow(),
                    row_count,
                    status,
                    error_message,
                    Json(metadata or {}),
                ),
            )

    def get_latest_timestamp(self, table: str, column: str = "time") -> Optional[datetime]:
        statement = sql.SQL("SELECT MAX({column}) AS latest FROM {table}").format(
            column=sql.Identifier(column),
            table=sql.Identifier(table),
        )
        row = self.fetch_one(statement)
        if row and row.get("latest"):
            return row["latest"]  # type: ignore[return-value]
        return None

    def get_row_count(self, table: str) -> int:
        """Return the current row count for ``table``."""
        statement = sql.SQL("SELECT COUNT(*) AS row_count FROM {table}").format(
            table=sql.Identifier(table)
        )
        row = self.fetch_one(statement)
        if not row:
            return 0
        count = row.get("row_count")
        return int(count) if count is not None else 0

    def fetch_time_range(
        self,
        table: str,
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        selected = sql.SQL(", ").join(map(sql.Identifier, columns)) if columns else sql.SQL("*")
        query = sql.SQL("SELECT {columns} FROM {table} WHERE 1=1").format(
            columns=selected,
            table=sql.Identifier(table),
        )
        params: list[Any] = []
        if start is not None:
            query += sql.SQL(" AND {col} >= %s").format(col=sql.Identifier("time"))
            params.append(start)
        if end is not None:
            query += sql.SQL(" AND {col} <= %s").format(col=sql.Identifier("time"))
            params.append(end)
        query += sql.SQL(" ORDER BY {col}").format(col=sql.Identifier("time"))

        with self.connection() as conn:
            return pd.read_sql(query.as_string(conn), conn, params=params)

    # ------------------------------------------------------------------
    # teardown
    # ------------------------------------------------------------------
    def close(self) -> None:
        self._pool.closeall()
        LOGGER.debug("Database connection pool closed")


__all__ = ["DatabaseManager", "DEFAULT_SCHEMA", "TableSize"]

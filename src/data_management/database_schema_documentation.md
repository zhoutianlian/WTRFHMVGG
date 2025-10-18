# FHMV Analytics Database Schema

This document captures the canonical tables managed by the data-management module. Execute `DatabaseManager.ensure_base_schema()` or run the DDL blocks below to bootstrap a clean database.

All tables live in the `public` schema and use `TIMESTAMPTZ` timestamps to guarantee timezone-aware semantics.

## Tables

### `btc_price_data`
| Column | Type | Description |
| --- | --- | --- |
| `time` | `TIMESTAMPTZ` (PK) | Hourly bar timestamp (UTC). |
| `price_usd` | `NUMERIC(20, 8)` | Hourly close price in USD. |
| `created_at` | `TIMESTAMPTZ` | Insert timestamp (defaults to `now()`). |
| `updated_at` | `TIMESTAMPTZ` | Last update timestamp (maintained on upsert). |

Indexes:
- `idx_btc_price_data_time` (btree on `time DESC`).

### `btc_liquidations`
| Column | Type | Description |
| --- | --- | --- |
| `time` | `TIMESTAMPTZ` (PK) | Hour timestamp aligned with Glassnode derivatives feed. |
| `long_liquidations_dominance` | `NUMERIC(12, 8)` | Share of liquidations attributable to long positions. |
| `futures_long_liquidations` | `NUMERIC(20, 8)` | Notional long liquidations during the hour. |
| `futures_short_liquidations` | `NUMERIC(20, 8)` | Notional short liquidations during the hour. |
| `created_at` | `TIMESTAMPTZ` | Insert timestamp. |
| `updated_at` | `TIMESTAMPTZ` | Last update timestamp. |

Indexes:
- `idx_btc_liquidations_time` (btree on `time DESC`).

### `btc_processed_data`
| Column | Type | Description |
| --- | --- | --- |
| `time` | `TIMESTAMPTZ` (PK) | Hourly time key shared with raw tables. |
| `price_usd` | `NUMERIC(20, 8)` | Copied price for convenient joins. |
| `long_dom_zscore` | `NUMERIC(18, 8)` | Z-score of long dominance (rolling window). |
| `liquidation_delta` | `NUMERIC(18, 8)` | Net difference: long minus short liquidations. |
| `liquidation_ratio` | `NUMERIC(18, 8)` | Ratio of long liquidations to total (bounded [0,1]). |
| `created_at` | `TIMESTAMPTZ` | Insert timestamp. |
| `updated_at` | `TIMESTAMPTZ` | Last update timestamp. |

Indexes:
- `idx_btc_processed_data_time` (btree on `time DESC`).

### `data_download_logs`
| Column | Type | Description |
| --- | --- | --- |
| `id` | `BIGSERIAL` | Primary key. |
| `dataset` | `TEXT` | Identifier for the ingestion job (e.g., `glassnode:btc`). |
| `started_at` | `TIMESTAMPTZ` | Job start time. |
| `completed_at` | `TIMESTAMPTZ` | Job completion time. |
| `row_count` | `INTEGER` | Rows inserted/updated by the job. |
| `status` | `TEXT` | `success`, `failed`, or `empty`. |
| `error_message` | `TEXT` | Failure detail when `status = 'failed'`. |
| `metadata` | `JSONB` | Structured diagnostic payload. |

Indexes:
- `idx_data_download_logs_dataset` (btree on `(dataset, started_at DESC)`).

### `data_pipeline_audit`
| Column | Type | Description |
| --- | --- | --- |
| `id` | `BIGSERIAL` | Primary key. |
| `event_time` | `TIMESTAMPTZ` | Event timestamp (`now()` by default). |
| `actor` | `TEXT` | User/process responsible for the change. |
| `action` | `TEXT` | Human-readable description (e.g., `VACUUM`, `manual backfill`). |
| `metadata` | `JSONB` | Additional structured context. |

## Schema Bootstrap
```sql
-- Invoke once when preparing a new database (run as db_admin).
SELECT 'Ensuring base schema' AS message;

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
```

## Maintenance Notes
- Run `VACUUM ANALYZE` regularly (`DatabaseManager.vacuum()` or `db_cli.sh status`).
- Prefer ingestion via `DatabaseManager.insert_dataframe()` or `db_cli.sh import-csv` to benefit from conflict-safe upserts.
- Update `setup_roles.sql` if new schemas or tables require custom privileges.

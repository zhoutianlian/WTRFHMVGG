# FHMV Data Management: DBA Manual

## 1. Module Overview
This module governs the database lifecycle for the FHMV trading model. It encapsulates configuration management, connection pooling, ingestion jobs, preprocessing logic, and read-side utilities, providing DBAs and quantitative engineers with a consistent toolset for PostgreSQL-backed analytics.

## 2. File Architecture
| File | Purpose |
| --- | --- |
| `config_manager.py` | Loads YAML/JSON configuration, applies environment overrides, and exposes structured database settings. |
| `database_manager.py` | High-level PostgreSQL wrapper with connection pooling, schema bootstrap, introspection, and bulk-ingestion helpers. |
| `data_downloader.py` | Glassnode API client plus orchestrator that hydrates hourly price and liquidation tables. |
| `data_preprocessor.py` | Transforms raw tables into engineered features (z-scores, ratios) and writes them back to PostgreSQL. |
| `data_reader.py` | Read-only façade used by analytics workflows to pull curated datasets or export tables. |
| `default_config.yaml` | Safe defaults for local development; environment variables always win. |
| `db_cli.sh` | Bash command-line utility for day-to-day DBA operations (status, connect, list, import/export). |
| `setup_roles.sql` | Idempotent role provisioning script defining `db_admin`, `quant_researcher`, and `data_ingestor`. |
| `database_schema_documentation.md` | Human-readable description of the canonical tables managed by this module. |
| `LATEST_DATABASE_STATUS.md` | Optional snapshot of row counts and coverage (update as needed). |

## 3. DBA Command Reference

### Service Management
Linux (systemd):
```bash
sudo systemctl status postgresql
sudo systemctl start postgresql
sudo systemctl stop postgresql
sudo systemctl restart postgresql
```

macOS (Homebrew services):
```bash
brew services list | grep postgresql
brew services start postgresql
brew services stop postgresql
brew services restart postgresql
```

### Database Connection
```bash
PGPASSWORD="$DB_PASSWORD" \ 
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -X
```
Set `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME` in your shell (or rely on `default_config.yaml` via `db_cli.sh`).

### Health & Status Checks
```sql
-- PostgreSQL server version
SELECT version();

-- Active connections for the current database
SELECT pid, usename, application_name, state, backend_start
FROM pg_stat_activity
WHERE datname = current_database()
ORDER BY backend_start DESC;

-- Database size
SELECT pg_size_pretty(pg_database_size(current_database())) AS database_size;

-- Top 10 largest tables (by total disk usage)
SELECT relname AS table_name,
       pg_size_pretty(pg_total_relation_size(relid)) AS total_size,
       pg_size_pretty(pg_relation_size(relid)) AS table_size,
       pg_size_pretty(pg_indexes_size(relid)) AS index_size
FROM pg_catalog.pg_statio_user_tables
ORDER BY pg_total_relation_size(relid) DESC
LIMIT 10;
```

### Data Inspection
Interactive `psql` meta-commands:
```
\l           -- list databases
\dt public.* -- list tables in the public schema
\d table_name -- describe table structure
```

Ad-hoc sampling:
```sql
SELECT * FROM btc_price_data ORDER BY time DESC LIMIT 10;
SELECT * FROM btc_processed_data ORDER BY time DESC LIMIT 10;
```

## 4. Data Import/Export Workflows (`db_cli.sh`)
1. **Status**: `./db_cli.sh status` &rarr; checks connectivity, service status, and active sessions.
2. **Connect**: `./db_cli.sh connect` &rarr; opens an authenticated `psql` shell using credentials from environment variables or `default_config.yaml`.
3. **List Tables**: `./db_cli.sh list-tables`
4. **Export**: `./db_cli.sh export-all-csv ./exports` &rarr; creates CSV per table in `./exports/` (directory auto-created).
5. **Import**: `./db_cli.sh import-csv btc_price_data ./imports/btc_price_data.csv` &rarr; loads CSV data with headers via `\COPY`.

Set `CONFIG_PATH=/path/to/config.yaml` or override `DB_*` environment variables to control connection parameters.

## 5. Security Roles & Permissions
`setup_roles.sql` provisions three environment-specific roles:

- **`db_admin`**: Full administrative authority on the target database, tables, and sequences. Suitable for lead DBAs and automated schema management.
- **`quant_researcher`**: Read-only access (CONNECT, USAGE on `public`, SELECT on all current/future tables and sequences). Intended for analysts, notebooks, and BI tooling.
- **`data_ingestor`**: Write-focused role (CONNECT, USAGE, INSERT, UPDATE). Delete privileges are explicitly revoked to avoid destructive operations by ETL jobs.

Run the script from `psql` as the database owner:
```bash
psql -d fhmv -f src/data_management/setup_roles.sql
```
Update passwords with `ALTER ROLE <role> WITH PASSWORD 'strong-secret';` immediately after creation.

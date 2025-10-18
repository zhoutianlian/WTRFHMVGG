#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH=${CONFIG_PATH:-"$SCRIPT_DIR/default_config.yaml"}

# Populate connection defaults from configuration file when explicit
# environment variables are not provided.
function _load_defaults_from_config() {
  [[ -f "$CONFIG_PATH" ]] || return 0
  local python_script
  read -r -d '' python_script <<'PY'
import os
import sys
try:
    import yaml
except ImportError:
    yaml = None
from pathlib import Path

config_path = Path(sys.argv[1])
if not config_path.exists() or yaml is None:
    sys.exit(0)
config = yaml.safe_load(config_path.read_text()) or {}
db = config.get("database", {})
for key, env_key in {
    "host": "DB_HOST",
    "port": "DB_PORT",
    "database": "DB_NAME",
    "user": "DB_USER",
    "password": "DB_PASSWORD",
}.items():
    value = db.get(key)
    if value in (None, ""):
        continue
    if env_key in os.environ:
        continue
    print(f"export {env_key}={value}")
PY
  eval "$(python - <<PY
$python_script
PY
" "$CONFIG_PATH")"
}

_load_defaults_from_config

DB_HOST=${DB_HOST:-localhost}
DB_PORT=${DB_PORT:-5432}
DB_NAME=${DB_NAME:-fhmv}
DB_USER=${DB_USER:-fhmv_admin}
DB_PASSWORD=${DB_PASSWORD:-}

PSQL_BASE=(psql -X -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" --set=ON_ERROR_STOP=on)

function _with_password() {
  if [[ -n "$DB_PASSWORD" ]]; then
    PGPASSWORD="$DB_PASSWORD" "$@"
  else
    "$@"
  fi
}

function usage() {
  cat <<USAGE
Usage: ./db_cli.sh <command> [arguments]

Commands:
  status                          Show PostgreSQL service and connection status
  connect                         Open an interactive psql session
  list-tables                     List tables in the public schema
  export-all-csv <directory>      Export each public table to CSV in the target directory
  import-csv <table> <csv-path>   Import CSV (with header) into the specified table via \COPY
USAGE
}

function cmd_status() {
  echo "Checking PostgreSQL connectivity..."
  _with_password pg_isready -h "$DB_HOST" -p "$DB_PORT" -d "$DB_NAME" -U "$DB_USER" || true
  echo

  if command -v systemctl >/dev/null 2>&1; then
    echo "systemd status (postgresql.service):"
    if systemctl status postgresql --no-pager >/dev/null 2>&1; then
      systemctl status postgresql --no-pager || true
    else
      echo "systemd unit 'postgresql' not present or requires privileges"
    fi
    echo
  fi

  if command -v brew >/dev/null 2>&1; then
    echo "Homebrew services:"; echo
    brew services list | grep -i postgresql || echo "postgresql not managed by Homebrew"
    echo
  fi

  echo "Active connections on $DB_NAME:"
  _with_password "${PSQL_BASE[@]}" -F $'\t' -A -c "SELECT pid, usename, application_name, state, backend_start FROM pg_stat_activity WHERE datname = current_database() ORDER BY backend_start DESC;" || true
}

function cmd_connect() {
  echo "Opening psql shell to $DB_NAME@$DB_HOST:$DB_PORT as $DB_USER"
  _with_password "${PSQL_BASE[@]}"
}

function cmd_list_tables() {
  _with_password "${PSQL_BASE[@]}" -At -c "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public' ORDER BY tablename;"
}

function cmd_export_all_csv() {
  local target_dir=${1:-}
  if [[ -z "$target_dir" ]]; then
    echo "Error: export-all-csv requires a target directory" >&2
    exit 1
  fi
  mkdir -p "$target_dir"
  mapfile -t tables < <(_with_password "${PSQL_BASE[@]}" -At -c "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public' ORDER BY tablename;")
  if [[ ${#tables[@]} -eq 0 ]]; then
    echo "No tables found in schema public" >&2
    exit 0
  fi
  for table in "${tables[@]}"; do
    local outfile="$target_dir/${table}.csv"
    echo "Exporting $table -> $outfile"
    _with_password "${PSQL_BASE[@]}" -c "\\copy (SELECT * FROM \"$table\") TO STDOUT WITH (FORMAT csv, HEADER true)" > "$outfile"
  done
  echo "Export complete."
}

function cmd_import_csv() {
  local table=${1:-}
  local csv_path=${2:-}
  if [[ -z "$table" || -z "$csv_path" ]]; then
    echo "Error: import-csv requires a table name and CSV path" >&2
    exit 1
  fi
  if [[ ! -f "$csv_path" ]]; then
    echo "Error: CSV file '$csv_path' not found" >&2
    exit 1
  fi
  echo "Importing $csv_path into $table"
  _with_password "${PSQL_BASE[@]}" -c "\\copy \"$table\" FROM '$csv_path' WITH (FORMAT csv, HEADER true)"
}

command=${1:-help}
shift $(( $# > 0 ? 1 : 0 ))

case "$command" in
  status) cmd_status "$@" ;;
  connect) cmd_connect "$@" ;;
  list-tables) cmd_list_tables "$@" ;;
  export-all-csv) cmd_export_all_csv "$@" ;;
  import-csv) cmd_import_csv "$@" ;;
  help|-h|--help) usage ;;
  *)
    echo "Unknown command: $command" >&2
    usage
    exit 1
    ;;
esac

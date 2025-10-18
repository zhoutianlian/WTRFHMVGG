#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import sys


TABLES = [
    'btc_price_data', 'btc_liquidations', 'btc_processed_data',
    'btc_features_rpn', 'btc_features_bin', 'btc_features_dominance',
    'btc_features_signals', 'btc_features_advanced', 'btc_plie',
    'btc_transfer_volume_raw', 'btc_transfer_volume_features_causal',
]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def get_db():
    repo_root = get_repo_root()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.data_management.config_manager import ConfigManager
    from src.data_management.database_manager import DatabaseManager
    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())
    return db


def read_table_status(db) -> dict:
    summary = {}
    for t in TABLES:
        try:
            # Probe existence
            exists_df = db.read_data(
                """
                SELECT COUNT(*) AS cnt
                FROM information_schema.tables
                WHERE table_schema='public' AND table_name=%s
                """,
                (t,)
            )
            if exists_df.empty or (exists_df.iloc[0]['cnt'] or 0) == 0:
                continue
            # Determine time column
            time_col = 'time'
            cols_info = db.read_data(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema='public' AND table_name=%s
                """,
                (t,)
            )
            columns = set(cols_info['column_name'].tolist()) if not cols_info.empty else set()
            if 'time' not in columns and 'timestamp' in columns:
                time_col = 'timestamp'
            q = f"SELECT COUNT(*) AS c, MIN({time_col}) AS min_t, MAX({time_col}) AS max_t FROM {t}"
            df = db.read_data(q)
            if df.empty:
                summary[t] = {"count": 0, "min": None, "max": None}
            else:
                r = df.iloc[0]
                summary[t] = {
                    "count": int(r.get('c') or 0),
                    "min": str(r.get('min_t')) if r.get('min_t') else None,
                    "max": str(r.get('max_t')) if r.get('max_t') else None,
                }
        except Exception as e:
            summary[t] = {"error": str(e)}
    return summary


def update_doc(summary: dict):
    repo_root = get_repo_root()
    doc_path = repo_root / 'src' / 'data_management' / 'database_schema_documentation.md'
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M')

    text = doc_path.read_text(encoding='utf-8')
    text_new = re.sub(
        pattern=r"\*Last Updated: .*?\*",
        repl=f"*Last Updated: {datetime.now().strftime('%B %d, %Y')}*",
        string=text,
        count=1,
    )
    lines = [
        "\n---\n\n",
        f"## Current Database Snapshot ({now_str})\n\n",
    ]
    for k in sorted(summary.keys()):
        v = summary[k]
        if 'error' in v:
            lines.append(f"- {k}: error: {v['error']}\n")
        else:
            lines.append(f"- {k}: {v['count']} rows, {v['min']} → {v['max']}\n")

    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(text_new)
        f.writelines(lines)


def main() -> int:
    db = get_db()
    summary = read_table_status(db)
    update_doc(summary)
    print("Updated documentation with current snapshot.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

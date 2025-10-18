#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.data_management.database_testing_suite import DatabaseTestingSuite
    out_dir = 'src/data_management/test_results_enhanced'
    suite = DatabaseTestingSuite(output_dir=out_dir)
    print('[gen] Generating PLIE dashboard (all history via large window)...')
    path = suite.create_plie_comprehensive_dashboard(8000)
    print('[gen] Done:', path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

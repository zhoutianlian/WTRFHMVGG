from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler

from liq_dataflow.core_config.settings import DATA_DIR
from liq_dataflow.detrend_model.pipline import TrendRiskFactorStrategy


def run_trf_once(*, data_dir: Path) -> None:
    strategy = TrendRiskFactorStrategy(data_dir, df_raw=None)
    strategy.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRF update on an hourly schedule.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Output directory (default: liq_dataflow/data).",
    )
    parser.add_argument(
        "--minute",
        type=int,
        default=0,
        help="Run at this minute every hour (0-59). Default: 0 (top of the hour).",
    )
    parser.add_argument(
        "--timezone",
        default=None,
        help="APScheduler timezone (e.g. 'UTC', 'Asia/Shanghai'); default uses local timezone.",
    )
    parser.add_argument("--run-on-start", action="store_true", help="Run once immediately on startup.")
    parser.add_argument("--once", action="store_true", help="Run once and exit.")
    args = parser.parse_args()

    if args.once:
        run_trf_once(data_dir=args.data_dir)
        return

    scheduler = BlockingScheduler(timezone=args.timezone) if args.timezone else BlockingScheduler()

    if args.run_on_start:
        scheduler.add_job(run_trf_once, "date", run_date=datetime.now(), kwargs={"data_dir": args.data_dir})

    scheduler.add_job(
        run_trf_once,
        "cron",
        minute=args.minute,
        kwargs={"data_dir": args.data_dir},
        max_instances=1,
        coalesce=True,
        misfire_grace_time=10 * 60,
    )

    print(f"[TRF] Scheduler started: every hour at :{args.minute:02d} (data_dir={args.data_dir})")
    scheduler.start()


if __name__ == "__main__":
    main()

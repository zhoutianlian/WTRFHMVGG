import logging
import os
from logging.handlers import TimedRotatingFileHandler
from typing import Optional


def setup_logging(log_dir: str = "logs", level: int = logging.INFO) -> None:
    """
    Configure root logger with daily rotating file handler under `log_dir`
    and console output. Log file name includes the current date.
    """
    os.makedirs(log_dir, exist_ok=True)
    logfile = os.path.join(log_dir, "app.log")
    file_handler = TimedRotatingFileHandler(
        logfile, when="midnight", interval=1, backupCount=14, encoding="utf-8", utc=False
    )
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logging.basicConfig(level=level, handlers=[file_handler, console_handler], force=True)

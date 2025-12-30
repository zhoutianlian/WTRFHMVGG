import subprocess
import time
import logging

from liq_dataflow.scheduler.config import Logger
from liq_dataflow.scheduler.notifier import send_email_notification


def watchdog(scheduler):
    Logger.log("Start Watchdog")
    while True:
        time.sleep(60)  # Check every 60 seconds
        if not scheduler.running:
            logging.log("Scheduler is not running. Restarting...", logging.WARNING)
            send_email_notification("Scheduler is not running. Restarting...")
            scheduler.start()
        else:
            logging.log("Scheduler is running.")

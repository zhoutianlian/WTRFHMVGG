import logging
import os
from datetime import datetime, timedelta

from liq_dataflow.utils.config_loader import load_config

LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

class Logger:
    def __init__(self, log_dir, config):
        """
        Initialize a logger for a specific module.
        :param module_name: Name of the module (e.g., 'strategy1', 'scheduler').
        :param log_level: Logging level (e.g., logging.DEBUG, logging.INFO).
        """
        self.log_dir = log_dir
        self.config = config
        self.module_name = self.config['logging']['log_module']
        self.log_level = LOG_LEVELS.get(self.config['logging']['level'], logging.INFO)
        self.retention = self.config['logging']['retention']
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logger()
        self._cleanup_old_logs()


    def _setup_logger(self):
        """
        Set up the logger with a file handler for daily log files.
        :return: Configured logger.
        """
        logger = logging.getLogger(self.module_name)
        logger.setLevel(self.log_level)

        # Create a formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Create a file handler for today's log file
        today = datetime.now().strftime('%Y-%m-%d')
        log_file = self.log_dir / f"{today}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)

        return logger

    def _cleanup_old_logs(self):
        """
        Delete log files older than 7 days.
        """
        cutoff_date = datetime.now() - timedelta(days=self.retention)
        for log_file in self.log_dir.glob("*.log"):
            file_date_str = log_file.stem
            file_date = datetime.strptime(file_date_str, '%Y-%m-%d')
            if file_date < cutoff_date:
                os.remove(log_file)
                print(f"Deleted old log file: {log_file}")

    def log(self, message, level=logging.INFO):
        """
        Log a message at the specified level.
        :param message: The message to log.
        :param level: The logging level (e.g., logging.DEBUG, logging.INFO).
        """
        if level == logging.DEBUG:
            self.logger.debug(message)
        elif level == logging.INFO:
            self.logger.info(message)
        elif level == logging.WARNING:
            self.logger.warning(message)
        elif level == logging.ERROR:
            self.logger.error(message)
        elif level == logging.CRITICAL:
            self.logger.critical(message)

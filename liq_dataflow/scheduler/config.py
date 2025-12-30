from pathlib import Path
from liq_dataflow.core.logger import Logger
from liq_dataflow.core_config.settings import LOGS_DIR
from liq_dataflow.utils.config_loader import load_config

# Initialize a logger and core_config
Config = load_config(Path(__file__).parent / 'config.yaml')
Logger = Logger(LOGS_DIR / "scheduler", Config)

from pathlib import Path

# Set the root directory as the parent directory of the core_config folder
ROOT_DIR = Path(__file__).resolve().parent.parent

# Example: Define other global settings
DATA_DIR = ROOT_DIR / "data"
LOGS_DIR = ROOT_DIR / "logs"

IS_TESTING = True
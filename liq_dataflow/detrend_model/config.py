from pathlib import Path

from liq_dataflow.core_config.settings import LOGS_DIR
from liq_dataflow.core.logger import Logger
from liq_dataflow.core.param_manager import ParameterManager, Parameter
from liq_dataflow.utils.config_loader import load_config

# Initialize a logger and core_config
Config = load_config(Path(__file__).parent / 'config.yaml')
Logger = Logger(LOGS_DIR / "detrend_model", Config)
DATA_HUB_DIR = Path(__file__).resolve().parent / 'data_hub'

# Create a ParameterManager for Detrend Operation
DetrendPM = ParameterManager()
DetrendPM.add_parameter(Parameter(name="wavelet", default_value="coif3", value_type=str,
                                description="The wavelet to use for reconstruction, built-in or custom",
                                constraints=None))
DetrendPM.add_parameter(Parameter(name="level", default_value=6,
                                value_type=int, description="The level of decomposition to reconstruct, If level is greater than the level of the input coefficients, \
                                the function will pad the coefficients with zeros",
                                constraints=None))
DetrendPM.add_parameter(Parameter(name="threshold_method", default_value="soft", value_type=str, description="Thresholding method",
                                constraints={'allowed': ['hard', 'soft']}))
DetrendPM.add_parameter(Parameter(name="window_size", default_value=24*360*2,
                                value_type=int, description="number of hours of history data tobe considered in detrend",
                                constraints={'min': 1}))
DetrendPM.add_parameter(Parameter(name="indicator", default_value="", value_type=str, description="Indicator tobe detrended",
                                constraints=None))
DetrendPM.add_parameter(Parameter(name="indicator_new", default_value="", value_type=str, description="Indicator after detrending",
                                constraints=None))

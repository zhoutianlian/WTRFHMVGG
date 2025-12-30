# core/base_pipeline.py
import os
from abc import ABC, abstractmethod
import logging

from liq_dataflow.core.file_manager import FileManager
from liq_dataflow.detrend_model.signal_release import SignalRelease
from liq_dataflow.robot_tencent.send import RobotTencent


class BaseStrategy(ABC):
    """Base class for trading strategies."""

    def __init__(self, config, logger, data_dir, df_raw=None):
        self.config = config
        self.model_name = self.config["model"]['model_name']
        self.df_raw = df_raw
        self.cal_window = 24*360*3
        self.logger = logger

        self.data_dir = data_dir
        self._prepare_data_directories()
        self.robot_internal = RobotTencent(self.logger, 'internal_url')
        self.robot_external = RobotTencent(self.logger, 'external_url')

    def set_param(self, param_name, new_value):
        """
        Change the value of a parameter dynamically.
        :param param_name: Name of the parameter to change.
        :param new_value: New value for the parameter.
        """
        if hasattr(self, param_name):
            setattr(self, param_name, new_value)
            print(f"Changed {param_name} to {new_value}")
        else:
            raise AttributeError(f"Parameter '{param_name}' does not exist in the class.")

    #my_instance.change_param("dynamic_param1", "new_value1")

    def _prepare_data_directories(self):
        """Ensure all required data subdirectories exist."""
        self.path_raw = self.data_dir / self.config["data"]['path_raw']
        self.path_clean = self.data_dir / self.config["data"]['path_clean']
        self.path_features = self.data_dir / self.config["data"]['path_features']
        self.path_signal = self.data_dir / self.config["data"]['path_signal']
        self.path_release = self.data_dir / self.config["data"]['path_release']
        self.data_dirs = [self.path_raw, self.path_clean, self.path_features, self.path_signal, self.path_release]
        for subdir in self.data_dirs:
            os.makedirs(subdir, exist_ok=True)
        self.logger.log(f"Data directories prepared at: {self.data_dir}")

    def get_subdir_path(self, subdir):
        """Get the path to a specific data subdirectory."""
        return os.path.join(self.data_dir, subdir)

    def new_file_manager(self):
        file_manager = FileManager(self.data_dirs)
        return file_manager

    def run(self):
        """Execute the strategy steps."""
        self.logger.log("Starting strategy.")
        df_raw = self.download_data()
        df_clean = self.preprocess_data(df_raw)
        df_features = self.feature_engineering(df_clean)
        self.feature_visualization(df_features)
        df_signals = self.signal_generation(df_features)
        self.save_record(df_signals)
        self.signal_release(df_signals)
        self.logger.log("Strategy execution completed.")

    @abstractmethod
    def download_data(self):
        pass

    @abstractmethod
    def preprocess_data(self, df_data):
        pass

    @abstractmethod
    def feature_engineering(self, df_data):
        pass

    @abstractmethod
    def feature_visualization(self, df_data):
        pass

    @abstractmethod
    def signal_generation(self, df_data):
        pass

    @abstractmethod
    def save_record(self, df_data):
        pass

    def signal_release(self, df_data):
        self.logger.log("Updating signal information tobe released externally.")

        signal_release = SignalRelease(df_data, self.path_release, self.model_name)
        signal_desc = signal_release.update_signal_desc()
        signal_plot_arrow = signal_release.update_signal_plot()

        self.logger.log(f"Finish updating desc and plot. \nInformation pending release stored at: {self.path_release}")
        for robot in [self.robot_internal, self.robot_external]:
            try:
                robot.send_to_client(signal_plot_arrow, True)
            except Exception as e:
                self.logger.log(f"Failed to send plots: {e}", logging.ERROR)
            try:
                robot.send_to_client(signal_desc, False)
            except Exception as e:
                self.logger.log(f"Failed to send message: {e}", logging.ERROR)
        self.logger.log(f"Finish release information to client.")
        return signal_desc, signal_plot_arrow

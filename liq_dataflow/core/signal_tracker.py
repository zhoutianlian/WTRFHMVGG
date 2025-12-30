import pandas as pd

class SignalTracker:
    def __init__(self, path_record):
        """
        Initialize the signal history manager.
        :param history_file: Path to the file storing signal history.
        """
        self.path_record = path_record
        self.record_file = path_record / 'signal_record.csv'
        self.record = self._load_record()

    def _load_record(self):
        """
        Load the signal history from the file.
        :return: DataFrame containing the signal history.
        """
        if self.record_file.exists():
            df_data = pd.read_csv(self.record_file, index_col=0)
            df_data = df_data.reset_index()
            df_data['time'] = pd.to_datetime(df_data['time'])
            return df_data
        else:
            return None

    def get_latest_time(self):
        """
        Get the timestamp of the latest signal in the history.
        :return: Latest timestamp or None if history is empty.
        """
        if self.record is not None:
            return self.record["time"].max()
        return None

    def update_record(self, new_signals):
        """
        Update the signal history with new signals that are newer than the latest timestamp.
        :param new_signals: DataFrame containing new signals.
        """
        if not new_signals.empty:
            latest_time = self.get_latest_time()
            if latest_time:
                new_signals = new_signals[new_signals["time"] > latest_time]
            if not new_signals.empty:
                if self.record is not None:
                    self.record = pd.concat([self.record, new_signals], ignore_index=True)
                else:
                    self.record = new_signals

        return self.record

    def report_record(self, df_data):
        df_data = df_data.copy()
        window_size = 12
        rolling_window = df_data['signal'].rolling(window=window_size, min_periods=window_size)

        # Check if all values in the window are equal to the current signal
        df_data['report_signal'] = (rolling_window.apply(lambda x: (x == x[-1]).all(), raw=True) * df_data['signal']).fillna(
            0).astype(int)
        return df_data

    def save_record(self, df, external_cols):
        df.to_csv(self.record_file, index=False)
        # External

        df_signal_class_external = df[external_cols]
        df_signal_class_external = df_signal_class_external.rename(columns={'tvl': 'mkt_pessimism_index'})
        df_signal_class_external.to_csv(self.path_record / 'signals_external.csv', index=False)
        df_signal_class_external.to_excel(self.path_record / 'signals_external.xlsx', index=False)


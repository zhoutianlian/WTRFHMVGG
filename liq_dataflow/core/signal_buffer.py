from abc import ABC, abstractmethod


class SignalBuffer(ABC):
    def __init__(self, buffer_window, col, col_new):
        self.buffer_window = buffer_window
        self.col = col
        self.col_new = col_new

    def apply(self, df):
        if self.col_new not in df.columns:
            df[self.col_new] = None
        df = self._cal_acc(df)
        df = self._buffer_rule(df)
        return df

    def _cal_acc(self, df):
        # Initialize the acc_signal column with 1
        df = df.copy()
        df = df.reset_index(drop=True)
        df['acc_signal'] = 1
        # Iterate through the DataFrame and count continuous occurrences
        for i in range(1, len(df)):
            if df.loc[i, self.col] == df.loc[i - 1, self.col]:
                df.loc[i, 'acc_signal'] = df.loc[i - 1, 'acc_signal'] + 1
        return df

    @abstractmethod
    def _buffer_rule(self, df):
        pass

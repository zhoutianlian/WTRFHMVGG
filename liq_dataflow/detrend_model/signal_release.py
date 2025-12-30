import pandas as pd
from datetime import datetime
from pathlib import Path

from liq_dataflow.utils.time import change_timezone
from liq_dataflow.visualizer.visualizer import PriceSignalPlot
from liq_dataflow.visualizer.plotly_signal import write_signal_arrow_dashboard


class SignalRelease():
    def __init__(self, df_data, output_dir, model_name):
        """
        Initialize the signal release.
        :param df_data: signal data
        :param output_dir:
        """
        self.df_data = df_data
        self.df_data = change_timezone(self.df_data, 'time', 8)
        self.output_dir = output_dir
        self.model_name = model_name

    def update_signal_desc(self):
        """
        Generate description of the signals, save into txt
        :param df:
        :param output_dir:
        :return:
        """
        df = self.df_data.copy()
        df = df.reset_index(drop=True)
        df['time'] = pd.to_datetime(df['time'])
        current_time = df.iloc[-1]['time'].strftime('%Y-%m-%d %H:%M:%S')

        signal_l1 = df.iloc[-1]['signal_l1']
        signal_l2 = df.iloc[-1]['signal_l2']
        signal_l3 = df.iloc[-1]['signal_l3']
        price = df.iloc[-1]['price']

        output = (
          f"{self.model_name}\n\n"
          f"Report Generated at:\n"
          f"  {current_time}\n"
          f"  Signal L1: {signal_l1}\n\n"
          f"  Signal L2: {signal_l2}\n\n"
          f"  Signal L3: {signal_l3}\n\n"
          f"  Price: {price:.2f}\n\n"
        )

        with open(self.output_dir / f"signal_report-{df.iloc[-1]['time'].strftime('%Y-%m-%d-%H')}.txt", 'w') as file:
            file.write(output)

        return output


    def update_signal_plot(self):
        """
        Visualize the signals, save as png
        :param df:
        :param output_dir:
        :return:
        """
        df = self.df_data.copy()
        df = df.reset_index()
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time')

        price_signal_arrow_plot = PriceSignalPlot(data=df,
                                                  start_date=None, end_date=None, n_days=90,
                                                  title=f'BTC On-Chain {self.model_name} Trading Signals-3M',
                                                  save_path=self.output_dir / 'signals_arrow',
                                                  locator_type='daily', interval=3, style='dark_background')
        signal_plot_arrow = price_signal_arrow_plot.plot_arrow()

        price_signal_arrow_plot_long = PriceSignalPlot(data=df,
                                                  start_date=None, end_date=None, n_days=None,
                                                  title=f'BTC On-Chain {self.model_name} Trading Signals',
                                                  save_path=self.output_dir / 'signals_arrow_long',
                                                  locator_type='monthly', interval=1, style='dark_background')
        signal_plot_arrow_long = price_signal_arrow_plot_long.plot_arrow()

        current_time = df.index.max()
        write_signal_arrow_dashboard(
            df,
            self.output_dir / f"signals_arrow-3M-{current_time.strftime('%Y-%m-%d-%H')}.html",
            n_days=90,
            title=f"BTC On-Chain {self.model_name} Trading Signals-3M - {current_time.strftime('%Y-%m-%d %H:%M')}",
        )
        write_signal_arrow_dashboard(
            df,
            self.output_dir / f"signals_arrow_long-{current_time.strftime('%Y-%m-%d-%H')}.html",
            n_days=None,
            title=f"BTC On-Chain {self.model_name} Trading Signals - {current_time.strftime('%Y-%m-%d %H:%M')}",
        )



        return signal_plot_arrow

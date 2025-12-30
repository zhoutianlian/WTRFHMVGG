import os
import datetime
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import DateFormatter, DayLocator, MonthLocator
from matplotlib.lines import Line2D
import warnings

from liq_dataflow.utils.time import filter_data

from PIL import Image

import matplotlib.image as mpimg
from matplotlib.patches import Patch


def merge_imgs(image_paths, img_path):
    # Load the images
    images = [Image.open(path) for path in image_paths]
    # Calculate the dimensions of the merged image
    widths, heights = zip(*(img.size for img in images))
    total_height = sum(heights)
    max_width = max(widths)

    # Create new images with the same width (max_width) and fill the extra space with white background
    padded_images = []
    for img in images:
        if img.width < max_width:
            # Create a new blank image with the max width and the same height as the original
            new_img = Image.new('RGB', (max_width, img.height), (255, 255, 255))  # White background
            # Calculate the x-offset to center the original image
            x_offset = (max_width - img.width) // 2
            # Paste the original image onto the new image
            new_img.paste(img, (x_offset, 0))
            padded_images.append(new_img)
        else:
            # If the image already has the max width, use it as is
            padded_images.append(img)

    # Merge the padded images vertically
    total_height = sum(img.height for img in padded_images)
    merged_image = Image.new('RGB', (max_width, total_height), (255, 255, 255))  # White background

    # Paste the padded images into the merged image
    y_offset = 0
    for img in padded_images:
        merged_image.paste(img, (0, y_offset))
        y_offset += img.height

    # Save the merged image
    merged_image.save(img_path)
    # Optionally, show the merged image
    # merged_image.show()
    # Delete the original images
    for path in image_paths:
        os.remove(path)

    # Read the PNG file into a NumPy array
    image_array = mpimg.imread(img_path)
    # Create a matplotlib Figure object
    merged_fig = plt.figure()
    # Add an axes to the figure
    ax = merged_fig.add_subplot(111)
    # Display the image on the axes
    ax.imshow(image_array)

    return merged_fig


class BaseVisualization:
    """
    Base Visualization Class
    Set uniform rules for style, filter data, date format
    vis color refer to
    https://www.color-hex.com/color/ffc0b0
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, locator_type, interval, style):
        plt.style.use('default')
        warnings.filterwarnings("ignore", category=UserWarning, message="The figure layout has changed to tight")

        self.data = data

        self.start_date = start_date
        self.end_date = end_date
        self.n_days = n_days

        self.title = title
        self.save_path = save_path

        self.locator_type = locator_type  # 'daily' or 'monthly'
        self.interval = interval

        self.style = style
        self.set_style()

        self.data = filter_data(self.data, self.n_days, self.start_date, self.end_date)
        self.current_time = self.data.iloc[-1]['time']
        self.data = self.data.set_index('time')

        self.title = f"{self.title} - {self.current_time.strftime('%Y-%m-%d %H:%M')}"
        self.save_path = f"{self.save_path}-{self.current_time.strftime('%Y-%m-%d-%H')}.png"


    def set_style(self):
        """
        Set fig size, font style
        popular styles: dark_background; seaborn-v0_8-darkgrid; seaborn-v0_8-white
        :return:
        """
        #plt.figure(figsize=(45, 10))
        plt.rcParams['figure.figsize'] = (45, 10)
        plt.rcParams['font.size'] = 12
        plt.style.use(self.style)
        plt.tight_layout()

    def set_locator_formatter(self, ax):
        if self.locator_type == 'daily':
            locator = DayLocator(interval=self.interval)  # every 1 dat
            formatter = DateFormatter('%Y-%m-%d')
        elif self.locator_type == 'monthly':
            locator = MonthLocator(interval=self.interval)  # every 1 month
            formatter = DateFormatter('%Y-%m')
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

    def save_plot(self, fig):
        fig.savefig(self.save_path, bbox_inches='tight')


class IndicatorWithPricePlot(BaseVisualization):
    """
    Plot price on ax1, indicator on ax2
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator

    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        # Plot price as a line on the left y-axis
        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.plot(self.data.index, self.data['price'], color='#f1c232', label='Price')
        ax1.tick_params(axis='y', labelcolor='#f1c232')

        # Create a second y-axis for risk_priority_number
        ax2 = ax1.twinx()
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.plot(self.data.index, self.data[self.indicator], label=f'{self.indicator}', color='#3d85c6')
        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path


class IndicatorColorPlot(BaseVisualization):
    """
    Plot Indicator, colord by a map of colors, use color indicator
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, color_indicator, map_color,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.color_indicator = color_indicator
        self.map_color = map_color

    def plot(self):
        # Initialize the plot
        fig, ax = plt.subplots()

        ax.set_xlabel('Time', fontsize=16, color='#5b5b5b', fontweight='bold')
        ax.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        self.data['color'] = self.data[self.color_indicator].map(self.map_color).fillna('grey')
        ax.scatter(
            self.data.index,
            self.data['price'],
            c=self.data['color'],
            s=10,  # Marker size
            alpha=0.7,
            label='Price'
        )
        ax.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax)
        ax.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        legend_elements = [
            Line2D([0], [0], marker='o', color='w',
                   label=f'bin{bin_idx}',
                   markerfacecolor=color, markersize=10)
            for bin_idx, color in self.map_color.items()
        ]
        if self.data['color'].str.lower().eq('grey').any():
            legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Others',
                                          markerfacecolor='grey', markersize=10))
        ax.legend(handles=legend_elements, title='Risk Priority Number Bins', bbox_to_anchor=(1.05, 1),
                   loc='upper left')
        self.save_plot(fig)
        return fig, self.save_path


class IndicatorColorPricePlot(BaseVisualization):
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, color_indicator, map_color,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.color_indicator = color_indicator
        self.map_color = map_color
        self.indicator_smooth = 'lld_cwt_kf_smooth'

    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        # Set x axis
        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        ax1.plot(self.data.index, self.data[self.price], color='#f1c232', label='Price', linewidth=1.5)
        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor='#f1c232')

        ax2 = ax1.twinx()
        self.data['color'] = self.data[self.color_indicator].map(self.map_color).fillna('grey')
        ax2.scatter(
            self.data.index,
            self.data[self.indicator],
            c=self.data['color'],
            s=5,  # Marker size
            alpha=0.7,
            label='Price'
        )
        ax2.plot(self.data.index, self.data[self.indicator_smooth], color='#f1c232', label='RPN_SMOOTH', linewidth=1)
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        legend_elements = [
            Line2D([0], [0], marker='o', color='w',
                   label=f'bin{bin_idx}',
                   markerfacecolor=color, markersize=10)
            for bin_idx, color in self.map_color.items()
        ]
        if self.data['color'].str.lower().eq('grey').any():
            legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Others',
                                          markerfacecolor='grey', markersize=10))
        ax2.legend(handles=legend_elements, title='Risk Priority Number Bins', bbox_to_anchor=(1.05, 1),
                   loc='upper left')
        self.save_plot(fig)
        return fig, self.save_path

class IndicatorColorPriceFillPlot(BaseVisualization):
    def __init__(self, data, start_date, end_date, n_days, title, save_path,
                 indicator, color_indicator, map_color, indicator_fill,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.indicator_fill = indicator_fill
        self.color_indicator = color_indicator
        self.map_color = map_color

    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        # Set x axis
        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        ax1.plot(self.data.index, self.data[self.price], color='#f1c232', label='Price', linewidth=1.5)
        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor='#f1c232')

        ax2 = ax1.twinx()
        self.data['color'] = self.data[self.color_indicator].map(self.map_color).fillna('grey')
        ax2.scatter(
            self.data.index,
            self.data[self.indicator],
            c=self.data['color'],
            s=5,  # Marker size
            alpha=0.7,
            label='Price'
        )

        # highlight area, low std, low mean
        # FLL dominant period
        ax2.fill_between(
            self.data.index,
            self.data[self.indicator],
            where=(self.data[self.indicator_fill] == 1),
            color='#b6d7a8',
            alpha=0.3,
            label=f'FLL Dominant'
        )
        # highlight area, low std, high mean
        # FSL dominant period
        ax2.fill_between(
            self.data.index,
            self.data[self.indicator],
            where=(self.data[self.indicator_fill] == -1),
            color='#ea9999',
            alpha=0.3,
            label=f'FSL Dominant'
        )

        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        legend_elements = [
            Line2D([0], [0], marker='o', color='w',
                   label=f'bin{bin_idx}',
                   markerfacecolor=color, markersize=10)
            for bin_idx, color in self.map_color.items()
        ]
        legend_elements.append(Patch(facecolor='#ea9999', alpha=0.3, label=f'FLL Dominant'))
        legend_elements.append(Patch(facecolor='#b6d7a8', alpha=0.3, label=f'FSL Dominant'))

        if self.data['color'].str.lower().eq('grey').any():
            legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Others',
                                          markerfacecolor='grey', markersize=10))
        ax2.legend(handles=legend_elements, title='Risk Priority Number Bins', bbox_to_anchor=(1.05, 1),
                   loc='upper left')
        self.save_plot(fig)
        return fig, self.save_path


class IndicatorsCorrThrPriceFillPlot(BaseVisualization):
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator1, indicator2,
                 thr1, thr2,
                 color_indicator, map_color,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator1 = indicator1
        self.indicator2 = indicator2
        self.thr1 = thr1
        self.thr2 = thr2
        self.color_indicator = color_indicator
        self.map_color = map_color

    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        # Plot price as a line on the left y-axis
        ax1.plot(self.data.index, self.data['price'], color='#f1c232', label='BTC Price', linewidth=1)
        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor='#f1c232')

        ax2 = ax1.twinx()
        ax2.plot(self.data.index, self.data[self.indicator1], color='#8fce00', label=f'{self.indicator1}', alpha=0.7)
        ax2.plot(self.data.index, self.data[self.indicator2], color='#f44336', label=f'{self.indicator2}', alpha=0.7)
        ax2.set_ylabel(f'{self.indicator1}', color='#8fce00')
        ax2.tick_params(axis='y', labelcolor='#8fce00')

        ax2.plot(self.data.index, self.data[self.thr1], color='#8fce00', label=f'{self.thr1}', linewidth=0.8, alpha=0.7)
        ax2.plot(self.data.index, self.data[self.thr2], color='#f44336', label=f'{self.thr2}', linewidth=0.8, alpha=0.7)

        self.data['fsl_rolling_median'] = self.data[self.indicator2].rolling(window=365 * 24, min_periods=1).quantile(0.5)
        self.data['fsl_rolling_low'] = self.data[self.indicator2].rolling(window=365 * 24, min_periods=1).quantile(0.25)

        ax2.plot(self.data.index, self.data['fsl_rolling_median'], color='#ea9999', label='fsl_rolling_median', linewidth=0.8, alpha=0.7)
        ax2.plot(self.data.index, self.data['fsl_rolling_low'], color='#f4cccc', label='fsl_rolling_low', linewidth=0.8, alpha=0.7)



        for key in self.map_color.keys():
            plt.fill_between(self.data.index, self.data[self.indicator1], self.data[self.indicator2], where=self.data[self.color_indicator] == key,
                             color=self.map_color[key], alpha=0.3)

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path


class IndicatorPosNegPriceFillPlot(BaseVisualization):
    """
    Plot price on ax1, indicator on ax2
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator,
                 label_pos, label_neg, fill_index,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.label_pos = label_pos
        self.label_neg = label_neg
        self.fill_index = fill_index

    def plot(self):
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.plot(self.data.index, self.data['price'], color='#f1c232', label='Price', alpha=0.6)

        for i in range(1, len(self.data.index)):
            if self.data[self.fill_index][i] == 1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8',
                                 alpha=0.1)
            elif self.data[self.fill_index][i] == -1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999',
                                 alpha=0.1)

        ax1.tick_params(axis='y', labelcolor='#f1c232')
        ax1.set_ylim(self.data['price'].min() - 500, self.data['price'].max() + 500)

        ax2 = ax1.twinx()
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.scatter(self.data.index[self.data[self.indicator] >= 0], self.data[self.indicator][self.data[self.indicator] >= 0],
                    color='#f44336', label=self.label_pos, alpha=0.5, s=1)
        ax2.scatter(self.data.index[self.data[self.indicator] < 0], self.data[self.indicator][self.data[self.indicator] < 0],
                    color='#8fce00', label=self.label_neg, alpha=0.5, s=1)

        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path



class IndicatorHighLowPriceFillPlot(BaseVisualization):
    """
    Plot price on ax1, indicator on ax2
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, indicator2,
                 label_high, label_low, fill_index,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.indicator2 = indicator2
        self.label_high = label_high
        self.label_low = label_low
        self.fill_index = fill_index

    def plot(self):
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.plot(self.data.index, self.data['price'], color='#f1c232', label='Price', alpha=0.6)

        for i in range(1, len(self.data.index)):
            if self.data[self.fill_index][i] == 1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8',
                                 alpha=0.1)
            elif self.data[self.fill_index][i] == -1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999',
                                 alpha=0.1)

        ax1.tick_params(axis='y', labelcolor='#f1c232')
        ax1.set_ylim(self.data['price'].min() - 500, self.data['price'].max() + 500)

        ax2 = ax1.twinx()
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        # ax2.scatter(self.data.index[self.data[self.indicator] >= 24*5], self.data[self.indicator][self.data[self.indicator] >= 24*5],
        #             color='#f44336', label=self.label_high, alpha=0.5, s=1)
        # ax2.scatter(self.data.index[self.data[self.indicator] < 24*5], self.data[self.indicator][self.data[self.indicator] < 24*5],
        #             color='#8fce00', label=self.label_low, alpha=0.5, s=1)


        # duration segment
        # Define conditions and corresponding colors
        conditions = [
            (self.data[self.indicator] > 0) & (self.data[self.indicator] < 36),
            (self.data[self.indicator] >= 36) & (self.data[self.indicator] < 48),
            (self.data[self.indicator] >= 48) & (self.data[self.indicator] < 24 * 5),
            (self.data[self.indicator] >= 24 * 5)
        ]
        colors = ['#d9ead3', '#b6d7a8', '#93c47d', '#6aa84f']

        # Plot each segment with its corresponding color
        for condition, color in zip(conditions, colors):
            subset = self.data[condition]
            if not subset.empty:
                ax2.scatter(subset.index, subset[self.indicator], color=color, s=1, alpha=0.7)

        ax2.scatter(self.data.index[self.data[self.indicator2] >= 3],
                    self.data[self.indicator2][self.data[self.indicator2] >= 3],
                    color='#f44336', label=self.label_high, alpha=0.5, s=1)
        ax2.scatter(self.data.index[self.data[self.indicator2] < 3],
                    self.data[self.indicator2][self.data[self.indicator2] < 3],
                    color='#8fce00', label=self.label_low, alpha=0.5, s=1)

        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path


class IndicatorPosNegFeaturePriceFillPlot(BaseVisualization):
    """
    Plot price on ax1, indicator on ax2
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, thr1, thr2,
                 label_pos, label_neg, fill_index, feature1, feature2,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.indicator = indicator
        self.thr1 = thr1
        self.thr2 = thr2
        self.label_pos = label_pos
        self.label_neg = label_neg
        self.fill_index = fill_index
        self.feature1 = feature1
        self.feature2 = feature2


    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        # Plot price as a line on the left y-axis
        ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.plot(self.data.index, self.data['price'], color='#f1c232', label='Price', alpha=0.6)

        for i in range(1, len(self.data.index)):
            if self.data[self.fill_index][i] == 1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8',
                                 alpha=0.1)
            elif self.data[self.fill_index][i] == -1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999',
                                 alpha=0.1)

        for time in self.data.index[self.data[self.feature1] == 1]:
            ax1.axvline(x=time, color='#38761d', linewidth=0.8, alpha=0.6)
        for time in self.data.index[self.data[self.feature1] == -1]:
            ax1.axvline(x=time, color='#cc0000', linewidth=0.8, alpha=0.6)

        for time in self.data.index[self.data[self.feature2] == 1]:
            ax1.axvline(x=time, color='#cc0000', linestyle='--', linewidth=0.8, alpha=0.6)
        for time in self.data.index[self.data[self.feature2] == -1]:
            ax1.axvline(x=time, color='#38761d', linestyle='--', linewidth=0.8, alpha=0.6)

        ax1.tick_params(axis='y', labelcolor='#f1c232')
        ax1.set_ylim(self.data['price'].min() - 500, self.data['price'].max() + 500)

        # Create a second y-axis for risk_priority_number
        ax2 = ax1.twinx()
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.scatter(self.data.index[self.data[self.indicator] >= 0], self.data[self.indicator][self.data[self.indicator] >= 0],
                    color='#f44336', label=self.label_pos, alpha=0.5, s=1)
        ax2.scatter(self.data.index[self.data[self.indicator] < 0], self.data[self.indicator][self.data[self.indicator] < 0],
                    color='#8fce00', label=self.label_neg, alpha=0.5, s=1)
        ax2.plot(self.data.index, self.data[self.thr1], color='#f44336', label=f'{self.thr1}', alpha=0.7)
        ax2.plot(self.data.index, self.data[self.thr2], color='#8fce00', label=f'{self.thr2}', alpha=0.7)

        ax2.tick_params(axis='y', labelcolor='#3d85c6')

        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path


class IndicatorBetaPriceFillPlot(BaseVisualization):
    """
    Plot price on ax1, indicator on ax2
    """
    def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator,
                 label_pos, label_neg, beta_short, beta_long, beta_12,
                 fill_index, feature, thr_lp, thr_ln,
                 locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.indicator = indicator
        self.label_pos = label_pos
        self.label_neg = label_neg
        self.beta_short = beta_short
        self.beta_long = beta_long
        self.beta_12 = beta_12
        self.fill_index = fill_index
        self.feature = feature
        self.thr_lp = thr_lp
        self.thr_ln = thr_ln


    def plot(self):
        # Initialize the plot
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
        ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)

        # Plot price as a line on the left y-axis
        ax1.set_ylabel('Beta', color='#f1c232', fontsize=16, fontweight='bold')
        ax1.plot(self.data.index, self.data[self.beta_short], color='#ffd966', label='beta_short', alpha=0.6)
        ax1.plot(self.data.index, self.data[self.beta_long], color='#93c47d', label='beta_long', alpha=0.6)
        ax1.plot(self.data.index, self.data[self.beta_12], color='#6aa84f', label='beta_12', alpha=0.6)

        ax1.plot(self.data.index, self.data[self.thr_lp], color='#b6d7a8', label=f'{self.thr_lp}', linewidth=0.8, alpha=0.7)
        ax1.plot(self.data.index, self.data[self.thr_ln], color='#b6d7a8', label=f'{self.thr_ln}', linewidth=0.8, alpha=0.7)

        for i in range(1, len(self.data.index)):
            if self.data[self.fill_index][i] == 1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data[self.beta_long][i - 1:i + 1], color='#b6d7a8',
                                 alpha=0.1)
            elif self.data[self.fill_index][i] == -1:
                ax1.fill_between(self.data.index[i - 1:i + 1], self.data[self.beta_long][i - 1:i + 1], color='#ea9999',
                                 alpha=0.1)

        for time in self.data.index[self.data[self.feature] == 1]:
            ax1.axvline(x=time, color='#38761d', linewidth=0.4, alpha=0.6)
        for time in self.data.index[self.data[self.feature] == -1]:
            ax1.axvline(x=time, color='#cc0000', linewidth=0.4, alpha=0.6)

        ax1.tick_params(axis='y', labelcolor='#f1c232')

        # Create a second y-axis for risk_priority_number
        ax2 = ax1.twinx()
        ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
        ax2.scatter(self.data.index[self.data[self.indicator] >= 0], self.data[self.indicator][self.data[self.indicator] >= 0],
                    color='#f44336', label=self.label_pos, alpha=0.5, s=1)
        ax2.scatter(self.data.index[self.data[self.indicator] < 0], self.data[self.indicator][self.data[self.indicator] < 0],
                    color='#8fce00', label=self.label_neg, alpha=0.5, s=1)

        ax2.tick_params(axis='y', labelcolor='#3d85c6')



        # Set style and labels
        self.set_locator_formatter(ax1)
        ax1.set_title(self.title, fontsize=30, fontweight='bold')

        # Add legend
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')

        self.save_plot(fig)
        return fig, self.save_path


class PriceSignalPlot(BaseVisualization):
    def __init__(self, data, start_date, end_date, n_days, title, save_path, locator_type, interval, style):
        super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
        self.price = 'price'
        self.signal = 'signal'

    def plot_arrow(self):
        # Initialize the plot
        fig, ax = plt.subplots()

        ax.plot(self.data.index, self.data['price'], linestyle='-', color='#f1c232', alpha=0.4, label='Price', linewidth=1)

        # Plot Buy Signals
        buy_signals_l1 = self.data[(self.data['signal_l1'] == 1) & (self.data['is_keep'] == 0) & (self.data['dominance_last'] == -1)]
        ax.scatter(buy_signals_l1.index, buy_signals_l1['price'], marker='^', color='#38761d', s=10, alpha=0.8,
                    label='Buy Signal L1')
        for time in self.data.index[self.data['signal_l2'] == 1]:
            ax.axvline(x=time, color='#6aa84f', linestyle='-', linewidth=0.4, alpha=0.4)
        sell_signals_l3 = self.data[self.data['signal_l3'] == -1]
        ax.scatter(sell_signals_l3.index, sell_signals_l3['price'], marker='*', color='#6aa84f', s=10, alpha=0.6,
                   label='Sell Signal L3')

        # Plot Sell Signals
        sell_signals_l1 = self.data[(self.data['signal_l1'] == -1) & (self.data['is_keep'] == 0) & (self.data['dominance_last'] == 1)]
        ax.scatter(sell_signals_l1.index, sell_signals_l1['price'], marker='v', color='#cc0000', s=10, alpha=0.6,
                    label='Sell Signal L1')
        for time in self.data.index[self.data['signal_l2'] == -1]:
            ax.axvline(x=time, color='#e06666', linestyle='-', linewidth=0.4, alpha=0.4)
        buy_signals_l3 = self.data[self.data['signal_l3'] == 1]
        ax.scatter(buy_signals_l3.index, buy_signals_l3['price'], marker='*', color='#e06666', s=10, alpha=0.6,
                   label='Buy Signal L3')

        # Change fill color based on 'dominance'
        for i in range(1, len(self.data.index)):
            if self.data['signal_l1'][i] == 1:
                ax.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#6aa84f',
                                alpha=0.2)
            elif self.data['signal_l1'][i] == -1:
                ax.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#e06666',
                                alpha=0.2)

        # Set style and labels
        self.set_locator_formatter(ax)
        ax.set_title(self.title, fontsize=30, fontweight='bold')
        ax.set_xlabel('Time', fontsize=16, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylabel('Price', color='#fff2cc', fontsize=16, fontweight='bold')
        ax.tick_params(axis='y', labelcolor='#fff2cc')
        ax.legend(loc='upper right', bbox_to_anchor=(1.05, 1))
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.ylim(self.data['price'].min()-500, self.data['price'].max()+500)
        self.save_plot(fig)
        #plt.show()
        return fig


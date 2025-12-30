
"""# EDA
* select a proper way to do binning
* define the params to do binning on RPN

## Visualization
"""

def select_time_period(df, start_time, end_time):
  # '1/1/21'
  start_time = pd.to_datetime(start_time)
  df['time'] = pd.to_datetime(df['time'])
  df = df[df['time'] >= start_time]
  df = df[df['time'] <= end_time]
  return df

def EDA_Stats(df, col):

  # Summary Statistics
  mean_lld = df[col].mean()
  median_lld = df[col].median()
  mode_lld = df[col].mode().values[0]
  variance_lld = df[col].var()
  std_dev_lld = df[col].std()
  quartiles = df[col].quantile([0.25, 0.5, 0.75])
  percentiles = df[col].quantile([0.1, 0.9])

  print("Summary Statistics:")
  print(f"Mean: {mean_lld}")
  print(f"Median: {median_lld}")
  print(f"Mode: {mode_lld}")
  print(f"Variance: {variance_lld}")
  print(f"Standard Deviation: {std_dev_lld}")
  print("Quartiles:\n", quartiles)
  print("Percentiles (10th and 90th):\n", percentiles)

def EDA_Dist_Vis(df, col):
  # Visualizations
  plt.figure(figsize=(15, 10))

  # Histogram
  plt.subplot(2, 2, 1)
  plt.hist(df[col], bins=30, color='skyblue', edgecolor='black')
  plt.title(f'Histogram of {col}')
  plt.xlabel(col)
  plt.ylabel('Frequency')

  # Box Plot
  plt.subplot(2, 2, 2)
  sns.boxplot(x=df[col], color='lightgreen')
  plt.title(f'Box Plot of {col}')
  plt.xlabel(col)

  # Density Plot (KDE Plot)
  plt.subplot(2, 2, 3)
  sns.kdeplot(df[col], fill=True, color='coral')
  plt.title(f'Density Plot (KDE) of {col}')
  plt.xlabel('LLD')

  plt.figure(figsize=(45, 8))

  # Time Series Line Plot
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  plt.tight_layout()
  plt.show()


def vis_price_indicator(df, col):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')
  # Initialize the plot
  fig, ax1 = plt.subplots(figsize=(45, 10))

  # Plot price as a line on the left y-axis
  ax1.set_xlabel('Time (Index)')
  ax1.set_ylabel('Price', color='blue')
  ax1.plot(df.index, df['price'], color='blue', label='Price')
  ax1.tick_params(axis='y', labelcolor='blue')

  # Define the locator: every month
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  # Apply the locator and formatter to the x-axis
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  # Rotate x-axis labels for better readability
  plt.xticks(rotation=45)

  # Create a second y-axis for risk_priority_number
  ax2 = ax1.twinx()
  ax2.set_ylabel(f'{col}', color='orange')
  ax2.plot(df.index, df[col], color='orange', label=f'{col}')
  ax2.tick_params(axis='y', labelcolor='orange')

  #ax2.axhline(y=0.5, color='yellow', linestyle='--', label='RPN = 0.5')

  ax1.legend(loc='upper left')
  ax2.legend(loc='upper right')

  plt.title(f'Price and {col}')
  #plt.savefig(os.path.join(PATH_CLEAN_DATA, 'BTC_Risk_Priority_Number_Highlighted_Area.png'))
  plt.show()




"""# Visualization"""

def select_time_period(df, start_time, end_time):
  # '1/1/21'
  start_time = pd.to_datetime(start_time)
  df['time'] = pd.to_datetime(df['time'])
  df = df[df['time'] >= start_time]
  df = df[df['time'] <= end_time]
  return df

def EDA_Stats(df, col):

  # Summary Statistics
  mean_lld = df[col].mean()
  median_lld = df[col].median()
  mode_lld = df[col].mode().values[0]
  variance_lld = df[col].var()
  std_dev_lld = df[col].std()
  quartiles = df[col].quantile([0.25, 0.5, 0.75])
  percentiles = df[col].quantile([0.1, 0.9])

  print("Summary Statistics:")
  print(f"Mean: {mean_lld}")
  print(f"Median: {median_lld}")
  print(f"Mode: {mode_lld}")
  print(f"Variance: {variance_lld}")
  print(f"Standard Deviation: {std_dev_lld}")
  print("Quartiles:\n", quartiles)
  print("Percentiles (10th and 90th):\n", percentiles)

def EDA_Dist_Vis(df, col):
  # Visualizations
  plt.figure(figsize=(15, 10))

  # Histogram
  plt.subplot(2, 2, 1)
  plt.hist(df[col], bins=30, color='skyblue', edgecolor='black')
  plt.title(f'Histogram of {col}')
  plt.xlabel(col)
  plt.ylabel('Frequency')

  # Box Plot
  plt.subplot(2, 2, 2)
  sns.boxplot(x=df[col], color='lightgreen')
  plt.title(f'Box Plot of {col}')
  plt.xlabel(col)

  # Density Plot (KDE Plot)
  plt.subplot(2, 2, 3)
  sns.kdeplot(df[col], fill=True, color='coral')
  plt.title(f'Density Plot (KDE) of {col}')
  plt.xlabel('LLD')

  plt.figure(figsize=(45, 8))

  # Time Series Line Plot
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  plt.tight_layout()
  plt.show()


def vis_price_indicator(df, col):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')
  # Initialize the plot
  fig, ax1 = plt.subplots(figsize=(45, 10))

  # Plot price as a line on the left y-axis
  ax1.set_xlabel('Time (Index)')
  ax1.set_ylabel('Price', color='blue')
  ax1.plot(df.index, df['price'], color='blue', label='Price')
  ax1.tick_params(axis='y', labelcolor='blue')

  # Define the locator: every month
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  # Apply the locator and formatter to the x-axis
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  # Rotate x-axis labels for better readability
  plt.xticks(rotation=45)

  # Create a second y-axis for risk_priority_number
  ax2 = ax1.twinx()
  ax2.set_ylabel(f'{col}', color='orange')
  ax2.plot(df.index, df[col], color='orange', label=f'{col}')
  ax2.tick_params(axis='y', labelcolor='orange')

  #ax2.axhline(y=0.5, color='yellow', linestyle='--', label='RPN = 0.5')

  ax1.legend(loc='upper left')
  ax2.legend(loc='upper right')

  plt.title(f'Price and {col}')
  #plt.savefig(os.path.join(PATH_CLEAN_DATA, 'BTC_Risk_Priority_Number_Highlighted_Area.png'))
  plt.show()

def vis_detrend(df, col, col_new):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  plt.figure(figsize=(45, 6))

  plt.plot(df.index, df[col], label='Original Signal')
  plt.plot(df.index, df[col_new], label='Reconstructed Signal', linestyle='--')

  # Define the locator: every month
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  # Apply the locator and formatter to the x-axis
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  # Rotate x-axis labels for better readability
  plt.xticks(rotation=45)

  plt.legend()
  plt.show()

def vis_price_status_indicator(df, col):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')
  # Initialize the plot
  fig, ax1 = plt.subplots(figsize=(45, 10))

  # Plot price as a line on the left y-axis
  ax1.set_xlabel('Time (Index)')
  ax1.set_ylabel('Price', color='blue')
  #ax1.plot(df.index, df['price'], color='blue', label='Price')

  color_map = {"Bull": "green", "BullPeak": "orange", "Bear": "red", "BearBottom": "darkred", "Shock": "grey"}
  colors = df["mkt_status"].map(color_map)
  ax1.scatter(df.index, df["price"], c=colors, label="Market Status", alpha=0.2, s=5)

  ax1.tick_params(axis='y', labelcolor='blue')

  # Define the locator: every month
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  # Apply the locator and formatter to the x-axis
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  # Rotate x-axis labels for better readability
  plt.xticks(rotation=45)

  # Create a second y-axis for risk_priority_number
  ax2 = ax1.twinx()
  ax2.set_ylabel('Risk Priority Number', color='orange')
  ax2.plot(df.index, df[col], color='orange', label='RPN')
  ax2.tick_params(axis='y', labelcolor='orange')

  #ax2.axhline(y=0.5, color='yellow', linestyle='--', label='RPN = 0.5')

  ax1.legend(loc='upper left')
  ax2.legend(loc='upper right')

  plt.title('Price and Risk Priority Number with Highlighted Areas')
  #plt.savefig(os.path.join(PATH_CLEAN_DATA, 'BTC_Risk_Priority_Number_Highlighted_Area.png'))
  plt.show()

  def select_time_period(df, start_time, end_time):
      # '1/1/21'
      start_time = pd.to_datetime(start_time)
      df['time'] = pd.to_datetime(df['time'])
      df = df[df['time'] >= start_time]
      df = df[df['time'] <= end_time]
      return df

  def EDA_Stats(df, col):
      # Summary Statistics
      mean_lld = df[col].mean()
      median_lld = df[col].median()
      mode_lld = df[col].mode().values[0]
      variance_lld = df[col].var()
      std_dev_lld = df[col].std()
      quartiles = df[col].quantile([0.25, 0.5, 0.75])
      percentiles = df[col].quantile([0.1, 0.9])

      print("Summary Statistics:")
      print(f"Mean: {mean_lld}")
      print(f"Median: {median_lld}")
      print(f"Mode: {mode_lld}")
      print(f"Variance: {variance_lld}")
      print(f"Standard Deviation: {std_dev_lld}")
      print("Quartiles:\n", quartiles)
      print("Percentiles (10th and 90th):\n", percentiles)

  def EDA_Dist_Vis(df, col):
      # Visualizations
      plt.figure(figsize=(15, 10))

      # Histogram
      plt.subplot(2, 2, 1)
      plt.hist(df[col], bins=30, color='skyblue', edgecolor='black')
      plt.title(f'Histogram of {col}')
      plt.xlabel(col)
      plt.ylabel('Frequency')

      # Box Plot
      plt.subplot(2, 2, 2)
      sns.boxplot(x=df[col], color='lightgreen')
      plt.title(f'Box Plot of {col}')
      plt.xlabel(col)

      # Density Plot (KDE Plot)
      plt.subplot(2, 2, 3)
      sns.kdeplot(df[col], fill=True, color='coral')
      plt.title(f'Density Plot (KDE) of {col}')
      plt.xlabel('LLD')

      plt.figure(figsize=(45, 8))

      # Time Series Line Plot
      df = df.copy()
      df['time'] = pd.to_datetime(df['time'])
      df = df.set_index('time')

      plt.tight_layout()
      plt.show()

  def vis_price_indicator(df, col):
      df = df.copy()
      df['time'] = pd.to_datetime(df['time'])
      df = df.set_index('time')
      # Initialize the plot
      fig, ax1 = plt.subplots(figsize=(45, 10))

      # Plot price as a line on the left y-axis
      ax1.set_xlabel('Time (Index)')
      ax1.set_ylabel('Price', color='blue')
      ax1.plot(df.index, df['price'], color='blue', label='Price')
      ax1.tick_params(axis='y', labelcolor='blue')

      # Define the locator: every month
      locator = MonthLocator(interval=1)  # every 1 month
      formatter = DateFormatter('%Y-%m')
      # Apply the locator and formatter to the x-axis
      plt.gca().xaxis.set_major_locator(locator)
      plt.gca().xaxis.set_major_formatter(formatter)
      # Rotate x-axis labels for better readability
      plt.xticks(rotation=45)

      # Create a second y-axis for risk_priority_number
      ax2 = ax1.twinx()
      ax2.set_ylabel(f'{col}', color='orange')
      ax2.plot(df.index, df[col], color='orange', label=f'{col}')
      ax2.tick_params(axis='y', labelcolor='orange')

      # ax2.axhline(y=0.5, color='yellow', linestyle='--', label='RPN = 0.5')

      ax1.legend(loc='upper left')
      ax2.legend(loc='upper right')

      plt.title(f'Price and {col}')
      # plt.savefig(os.path.join(PATH_CLEAN_DATA, 'BTC_Risk_Priority_Number_Highlighted_Area.png'))
      plt.show()

  def vis_price(df):
      df = df.copy()
      df['time'] = pd.to_datetime(df['time'])
      df = df.set_index('time')
      # Initialize the plot
      fig, ax1 = plt.subplots(figsize=(45, 20))

      # Plot price as a line on the left y-axis
      ax1.set_xlabel('Time (Index)')
      ax1.set_ylabel('Price', color='grey')
      ax1.plot(df.index, df['price'], color='orange', label='Price')
      ax1.tick_params(axis='y', labelcolor='orange')

      # Define the locator: every month
      locator = MonthLocator(interval=1)  # every 1 month
      formatter = DateFormatter('%Y-%m')
      # Apply the locator and formatter to the x-axis
      plt.gca().xaxis.set_major_locator(locator)
      plt.gca().xaxis.set_major_formatter(formatter)
      # Rotate x-axis labels for better readability
      plt.xticks(rotation=45)

      plt.legend(loc='upper right')

      plt.title(f'BTC Price')
      plt.show()

  def vis_detrend(df, col, col_new):
      df = df.copy()
      df['time'] = pd.to_datetime(df['time'])
      df = df.set_index('time')

      plt.figure(figsize=(45, 6))

      plt.plot(df.index, df[col], label='Original Signal')
      plt.plot(df.index, df[col_new], label='Reconstructed Signal', linestyle='--')

      # Define the locator: every month
      locator = MonthLocator(interval=1)  # every 1 month
      formatter = DateFormatter('%Y-%m')
      # Apply the locator and formatter to the x-axis
      plt.gca().xaxis.set_major_locator(locator)
      plt.gca().xaxis.set_major_formatter(formatter)
      # Rotate x-axis labels for better readability
      plt.xticks(rotation=45)

      plt.legend()
      plt.show()

  vis_price(select_time_period(df_price_tvl, '2/1/24', '12/1/24'))
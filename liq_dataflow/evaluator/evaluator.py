



"""# Test & Evaluation"""

def cal_portfolio_performance_full_position(df: pd.DataFrame, initial_capital: float = 1000000) -> pd.DataFrame:
    """
    Calculates the portfolio performance based on trading signals.
    Args:
      df (pd.DataFrame): DataFrame containing 'time', 'price', and 'signal' columns.
      initial_capital (float, optional): Starting cash. Defaults to 100000.
      trade_size (int, optional): Number of shares to trade per signal. Defaults to 100.
    Returns:
      pd.DataFrame: DataFrame with portfolio performance metrics.

      period * 2
      build position
      clear position

      buy:
      current cash * 100%
      sell:
      current cash * 100%
      adjust the ratio of trading according to the other situation

      transaction fee:
      0.095%, 100W, VIP1
      refer to: https://www.binance.info/zh-CN/fee/schedule

    """
    transaction_fee_ratio = 0.00095
    cash = initial_capital
    holdings = 0
    portfolio_values = []
    cash_history = []
    holdings_history = []

    for index, row in df.iterrows():
        signal = row['signal']
        price = row['price']
        time = row['time']

        if signal == 1:
            # Buy signal, buy with total cash, include trading fee
            transaction_position = cash/(1+transaction_fee_ratio)
            transaction_fee = transaction_position * transaction_fee_ratio
            trade_size = transaction_position/price
            total_cost = transaction_position + transaction_fee
            if cash >= total_cost:
                cash -= total_cost
                holdings += trade_size
                print(f"{time} - Buy: {trade_size} shares at ${price} each. Total Cost: ${total_cost:.2f}")
            else:
                print(f"{time} - Buy Signal Ignored: Insufficient cash to buy {trade_size} shares at ${price} each.")

        elif signal == -1:
            # Sell signal, sell all position
            trade_size = holdings
            transaction_position = trade_size * price
            transaction_fee = transaction_position * transaction_fee_ratio
            total_revenue = transaction_position - transaction_fee
            if holdings >= trade_size:
                cash += total_revenue
                holdings -= trade_size
                print(f"{time} - Sell: {trade_size} shares at ${price} each. Total Revenue: ${total_revenue:.2f}")
            else:
                print(f"{time} - Sell Signal Ignored: Insufficient holdings to sell {trade_size} shares at ${price} each.")

        else:
            # Hold signal
            pass  # No action

        # Calculate total portfolio value
        total_portfolio_value = cash + (holdings * price)
        portfolio_values.append(total_portfolio_value)
        cash_history.append(cash)
        holdings_history.append(holdings)

    # Add portfolio metrics to DataFrame
    df['cash'] = cash_history
    df['holdings'] = holdings_history
    df['total_portfolio_value'] = portfolio_values

    # Calculate final metrics
    final_cash = df['cash'].iloc[-1]
    final_holdings = df['holdings'].iloc[-1]
    final_price = df['price'].iloc[-1]
    final_portfolio_value = df['total_portfolio_value'].iloc[-1]
    profit = final_portfolio_value - initial_capital
    total_share = initial_capital/1

    print("\nFinal Portfolio Summary:")
    print(f"Final Cash: ${final_cash:.2f}")
    print(f"Final Holdings: {final_holdings} shares")
    print(f"Final Portfolio Value: ${final_portfolio_value:.2f}")
    print(f"Total Profit: ${profit:.2f}")
    print(f"Net Value per Share: ${final_portfolio_value/total_share:.2f}")

    return df

# Test Execution

df_performance_tvl = cal_portfolio_performance_full_position(df_signal_class)
print(df_performance_tvl.head())

"""## Visualize Portfolio Performace"""

def plot_portfolio_value(df, title, filename):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  fig, ax1 = plt.subplots(figsize=(45, 10))

  # Plot 'price' on the first y-axis (ax1)
  color = 'tab:blue'
  ax1.set_xlabel('Time', fontsize=14)
  ax1.set_ylabel('Price', color=color, fontsize=14)
  ax1.plot(df.index, df['price'], color=color, label='Price', linewidth=2)
  ax1.tick_params(axis='y', labelcolor=color)

  # Format the x-axis to show time more clearly (optional, for long time series)
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  ax1.xaxis.set_major_formatter(formatter)
  ax1.xaxis.set_major_locator(locator)
  plt.xticks(rotation=45)

  ax2 = ax1.twinx()  # instantiate a second y-axis sharing the same x-axis
  color = 'tab:green'
  ax2.set_ylabel('Portfolio Value', color=color, fontsize=14)
  ax2.plot(df.index, df['total_portfolio_value'], color=color, label='Portfolio Value', linewidth=2, linestyle='--')
  ax2.tick_params(axis='y', labelcolor=color)

  plt.grid(True, linestyle='--', alpha=0.6)
  plt.legend()

  plt.tight_layout()

  plt.title(title)
  plt.savefig(os.path.join(PATH_STRATEGY_DATA, filename))
  plt.show()

def vis_portfolio_value(df, title, filename):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  fig, ax = plt.subplots(figsize=(45, 10))
  plt.style.use('dark_background')

  # Format the x-axis to show time more clearly (optional, for long time series)
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  ax.xaxis.set_major_formatter(formatter)
  ax.xaxis.set_major_locator(locator)
  plt.xticks(rotation=45)

  ax.set_xlabel('Time', fontsize=14)
  ax.set_ylabel('Portfolio Value', color='#f1c232', fontsize=14)
  ax.plot(df.index, df['total_portfolio_value']/1000000, color='#f1c232', label='Portfolio Value', linewidth=2, linestyle='--')
  ax.tick_params(axis='y', labelcolor='#f1c232')

  plt.legend()

  plt.tight_layout()

  plt.title(title, fontsize=30, weight='bold')
  plt.savefig(os.path.join(PATH_STRATEGY_DATA, filename))
  plt.show()

vis_portfolio_value(select_time_period(df_performance_tvl, '7/1/15', '1/1/17'),
                    "Portfolio Value With TVL", 'portfolio_kmeans.png')

vis_portfolio_value(select_time_period(df_performance_tvl, '1/1/17', '1/1/21'), "Portfolio Value With TVL", 'portfolio_kmeans.png')

vis_portfolio_value(select_time_period(df_performance_tvl, '1/1/21', '12/23/24'), "Portfolio Value With TVL", 'portfolio_kmeans.png')

df_temp = select_time_period(df_performance_tvl, '2/1/21', '12/23/24')
df_temp

print(df_temp['total_portfolio_value'].iloc[0])
print(df_temp['total_portfolio_value'].iloc[-1])
print(df_temp['total_portfolio_value'].iloc[-1]/df_temp['total_portfolio_value'].iloc[0])

def plot_price_with_signals(df):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  current_time = df_signal_class.iloc[-1]['time']
  df = df.set_index('time')

  plt.figure(figsize=(45, 10))
  plt.style.use('dark_background')
  plt.plot(df.index, df['price'], linestyle='-', color='#f1c232', alpha=0.6, label='Price', linewidth=1.5)

  # Plot Buy Signals
  buy_signals = df[df['signal'] == 1]
  plt.scatter(buy_signals.index, buy_signals['price'], marker='^', color='#8fce00', s=50, alpha=0.6, label='Buy Signal')

  # Plot Sell Signals
  sell_signals = df[df['signal'] == -1]
  plt.scatter(sell_signals.index, sell_signals['price'], marker='v', color='#f44336', s=50, alpha=0.6, label='Sell Signal')

  plt.title('Price Chart with Buy/Sell Signals')
  plt.xlabel('Time', color='#f1c232', fontsize=14)
  plt.ylabel('Price ($)', color='#f1c232', fontsize=14)
  plt.legend()

  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  plt.xticks(rotation=45)

  plt.tight_layout()
  plt.grid(True, linestyle='--', alpha=0.6)

  plt.title(f"BTC On-Chain Market Pessimism Index Model Trading Signals - {current_time.strftime('%Y-%m-%d %H:%M')}",
            fontsize=30, weight='bold')
  #plt.savefig(os.path.join(PATH_STRATEGY_DATA, filename))
  plt.show()

plot_price_with_signals(select_time_period(df_performance_tvl, '7/1/15', '1/1/17'), "Price & Trade Signal For Trend Market", 'price_signal_trend.png')

plot_price_with_signals(select_time_period(df_signal_class, '1/1/17', '1/1/21'), "Price & Trade Signal For Trend Market", 'price_signal_trend.png')

plot_price_with_signals(select_time_period(df_signal_class, '1/1/21', '12/26/24'))

df_tmp = select_time_period(df_signal, '6/20/24', '6/25/24')
for i in df_tmp.iterrows():
  print(i)


"""# Test & Evaluation"""

def cal_portfolio_performance_full_position(df: pd.DataFrame, initial_capital: float = 1000000) -> pd.DataFrame:
    """
    Calculates the portfolio performance based on trading signals.
    Args:
      df (pd.DataFrame): DataFrame containing 'time', 'price', and 'signal' columns.
      initial_capital (float, optional): Starting cash. Defaults to 100000.
      trade_size (int, optional): Number of shares to trade per signal. Defaults to 100.
    Returns:
      pd.DataFrame: DataFrame with portfolio performance metrics.

      period * 2
      build position
      clear position

      buy:
      current cash * 100%
      sell:
      current cash * 100%
      adjust the ratio of trading according to the other situation

      transaction fee:
      0.095%, 100W, VIP1
      refer to: https://www.binance.info/zh-CN/fee/schedule

    """
    transaction_fee_ratio = 0.00095
    cash = initial_capital
    holdings = 0
    portfolio_values = []
    cash_history = []
    holdings_history = []

    for index, row in df.iterrows():
        signal = row['signal']
        price = row['price']
        time = row['time']

        if signal == 1:
            # Buy signal, buy with total cash, include trading fee
            transaction_position = cash/(1+transaction_fee_ratio)
            transaction_fee = transaction_position * transaction_fee_ratio
            trade_size = transaction_position/price
            total_cost = transaction_position + transaction_fee
            if cash >= total_cost:
                cash -= total_cost
                holdings += trade_size
                print(f"{time} - Buy: {trade_size} shares at ${price} each. Total Cost: ${total_cost:.2f}")
            else:
                print(f"{time} - Buy Signal Ignored: Insufficient cash to buy {trade_size} shares at ${price} each.")

        elif signal == -1:
            # Sell signal, sell all position
            trade_size = holdings
            transaction_position = trade_size * price
            transaction_fee = transaction_position * transaction_fee_ratio
            total_revenue = transaction_position - transaction_fee
            if holdings >= trade_size:
                cash += total_revenue
                holdings -= trade_size
                print(f"{time} - Sell: {trade_size} shares at ${price} each. Total Revenue: ${total_revenue:.2f}")
            else:
                print(f"{time} - Sell Signal Ignored: Insufficient holdings to sell {trade_size} shares at ${price} each.")

        else:
            # Hold signal
            pass  # No action

        # Calculate total portfolio value
        total_portfolio_value = cash + (holdings * price)
        portfolio_values.append(total_portfolio_value)
        cash_history.append(cash)
        holdings_history.append(holdings)

    # Add portfolio metrics to DataFrame
    df['cash'] = cash_history
    df['holdings'] = holdings_history
    df['total_portfolio_value'] = portfolio_values

    # Calculate final metrics
    final_cash = df['cash'].iloc[-1]
    final_holdings = df['holdings'].iloc[-1]
    final_price = df['price'].iloc[-1]
    final_portfolio_value = df['total_portfolio_value'].iloc[-1]
    profit = final_portfolio_value - initial_capital
    total_share = initial_capital/1

    print("\nFinal Portfolio Summary:")
    print(f"Final Cash: ${final_cash:.2f}")
    print(f"Final Holdings: {final_holdings} shares")
    print(f"Final Portfolio Value: ${final_portfolio_value:.2f}")
    print(f"Total Profit: ${profit:.2f}")
    print(f"Net Value per Share: ${final_portfolio_value/total_share:.2f}")

    return df

# Test Execution

df_performance_kmeans = cal_portfolio_performance_full_position(df_signal_class)
print(df_performance_kmeans.head())

"""## Visualize Portfolio Performace"""

# Commented out IPython magic to ensure Python compatibility.
# %matplotlib inline
sns.set(style="whitegrid")

def plot_portfolio_value(df, title, filename):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  fig, ax1 = plt.subplots(figsize=(45, 10))

  # Plot 'price' on the first y-axis (ax1)
  color = 'tab:blue'
  ax1.set_xlabel('Time', fontsize=14)
  ax1.set_ylabel('Price', color=color, fontsize=14)
  ax1.plot(df.index, df['price'], color=color, label='Price', linewidth=2)
  ax1.tick_params(axis='y', labelcolor=color)

  # Format the x-axis to show time more clearly (optional, for long time series)
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  ax1.xaxis.set_major_formatter(formatter)
  ax1.xaxis.set_major_locator(locator)
  plt.xticks(rotation=45)

  ax2 = ax1.twinx()  # instantiate a second y-axis sharing the same x-axis
  color = 'tab:green'
  ax2.set_ylabel('Portfolio Value', color=color, fontsize=14)
  ax2.plot(df.index, df['total_portfolio_value'], color=color, label='Portfolio Value', linewidth=2, linestyle='--')
  ax2.tick_params(axis='y', labelcolor=color)

  plt.grid(True, linestyle='--', alpha=0.6)
  plt.legend()

  plt.tight_layout()

  plt.title(title)
  plt.savefig(os.path.join(PATH_STRATEGY, filename))
  plt.show()

def vis_portfolio_value(df, title, filename):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  df = df.set_index('time')

  fig, ax = plt.subplots(figsize=(45, 10))
  plt.style.use('dark_background')

  # Format the x-axis to show time more clearly (optional, for long time series)
  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  ax.xaxis.set_major_formatter(formatter)
  ax.xaxis.set_major_locator(locator)
  plt.xticks(rotation=45)

  ax.set_xlabel('Time', fontsize=14)
  ax.set_ylabel('Portfolio Value', color='#f1c232', fontsize=14)
  ax.plot(df.index, df['total_portfolio_value']/1000000, color='#f1c232', label='Portfolio Value', linewidth=2, linestyle='--')
  ax.tick_params(axis='y', labelcolor='#f1c232')

  plt.legend()

  plt.tight_layout()

  plt.title(title, fontsize=30, weight='bold')
  plt.savefig(os.path.join(PATH_STRATEGY, filename))
  plt.show()

vis_portfolio_value(select_time_period(df_performance_kmeans, '2/1/21', '1/1/23'), "Portfolio Value With RPN Kmeans", 'portfolio_kmeans.png')

vis_portfolio_value(select_time_period(df_performance_kmeans, '1/1/23', '12/23/24'), "Portfolio Value With RPN Kmeans", 'portfolio_kmeans.png')

df_performance_kmeans

# Test Execution
plot_portfolio_value(df_performance_kmeans, "Portfolio Value With RPN Kmeans", 'portfolio_kmeans.png')

def plot_price_with_signals(df):
  df = df.copy()
  df['time'] = pd.to_datetime(df['time'])
  current_time = df_signal_class.iloc[-1]['time']
  df = df.set_index('time')

  plt.figure(figsize=(45, 10))
  plt.style.use('dark_background')
  plt.plot(df.index, df['price'], linestyle='-', color='#f1c232', alpha=0.6, label='Price', linewidth=1.5)

  # Plot Buy Signals
  buy_signals = df[df['signal'] == 1]
  plt.scatter(buy_signals.index, buy_signals['price'], marker='^', color='#8fce00', s=30, alpha=0.6, label='Buy Signal')

  # Plot Sell Signals
  sell_signals = df[df['signal'] == -1]
  plt.scatter(sell_signals.index, sell_signals['price'], marker='v', color='#f44336', s=30, alpha=0.6, label='Sell Signal')

  plt.title('Price Chart with Buy/Sell Signals')
  plt.xlabel('Time', color='#f1c232', fontsize=14)
  plt.ylabel('Price ($)', color='#f1c232', fontsize=14)
  plt.legend()

  locator = MonthLocator(interval=1)  # every 1 month
  formatter = DateFormatter('%Y-%m')
  plt.gca().xaxis.set_major_locator(locator)
  plt.gca().xaxis.set_major_formatter(formatter)
  plt.xticks(rotation=45)

  plt.tight_layout()
  plt.grid(True, linestyle='--', alpha=0.6)


  plt.title(f"BTC On-Chain Trend Risk Model Trading Signals - {current_time.strftime('%Y-%m-%d %H:%M')}",
            fontsize=30, weight='bold')
  #plt.savefig(os.path.join(PATH_STRATEGY, filename))
  plt.show()

plot_price_with_signals(select_time_period(df_performance_kmeans, '2/1/21', '1/1/23'), "Price & Trade Signal For Trend Market", 'price_signal_trend.png')

plot_price_with_signals(select_time_period(df_performance_kmeans, '1/1/23', '12/23/24'), "Price & Trade Signal For Trend Market", 'price_signal_trend.png')

# Test Execution
plot_price_with_signals(df_signal_class)

"""# Optimization"""

# Define a backtest engine to simulate portfolio performance
def backtest_portfolio(df, signal_params, max_drawdown_limit=0.25):
  df_signal = generate_BTC_trade_signals_kmeans(df, signal_params)
  df_performance = cal_portfolio_performance_full_position(df_signal)

  df_performance['time'] = pd.to_datetime(df_performance['time'])
  df_performance.set_index('time', inplace=True)

  df_performance['returns'] = df_performance['total_portfolio_value'].pct_change()
  annualized_return = (1 + df_performance['returns'].mean())**(24 * 365) - 1
  downside_returns = df_performance['returns'][df_performance['returns'] < 0]
  downside_deviation = downside_returns.std() * np.sqrt(24 * 365)  # Annualized downside deviation
  risk_free_rate = 0.025  # Assume a risk-free rate of 2.5%
  sortino_ratio = (annualized_return - risk_free_rate) / downside_deviation

  df_performance['cumulative_max'] = df_performance['total_portfolio_value'].cummax()
  df_performance['drawdown'] = (df_performance['total_portfolio_value'] - df_performance['cumulative_max']) / \
    df_performance['cumulative_max']

  max_drawdown = df_performance['drawdown'].min()

  if max_drawdown < -max_drawdown_limit:
      return -np.inf  # Penalize if the drawdown exceeds the limit
  return sortino_ratio  # Return Sharpe ratio for optimization


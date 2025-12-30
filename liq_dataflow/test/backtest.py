# 五、回测框架
#
# 回测框架用于评估策略的有效性，我们将设计一个简单的回测框架，记录每次交易后的账户余额和收益。

class Backtest:
    def __init__(self, fund_pool, trade_strategy):
        self.fund_pool = fund_pool
        self.trade_strategy = trade_strategy
        self.history = []

    def run(self, signals, amount):
        """回测执行交易"""
        for signal in signals:
            self.trade_strategy.buy(signal)
            self.history.append((signal, self.fund_pool.get_total_value()))
            print(f"Total value after buying {signal}: {self.fund_pool.get_total_value()}")
        # 卖出
        self.trade_strategy.sell(signals[0], amount)
        self.history.append(('sell', self.fund_pool.get_total_value()))
        print(f"Total value after sell: {self.fund_pool.get_total_value()}")

    def print_history(self):
        """打印回测历史"""
        print("\nBacktest History:")
        for entry in self.history:
            print(entry)

NOTES = r"""
示例
backtest = Backtest(fund_pool, trade_strategy)
backtest.run(['signal_1', 'signal_2'], 1000)
backtest.print_history()

解释：
        •        Backtest 类用于回测策略，记录每次买入后的账户总值，并模拟卖出操作。
        •        run 方法执行一个简单的买入-卖出操作并记录历史。

总结与下一步

我们已经实现了资金池管理、仓位分配、买卖策略、信号优先级处理和回测框架的核心部分。下一步，我们可以在此基础上添加更多复杂的功能，如：
        1.        动态调整信号优先级：根据市场波动性自动调整信号优先级。
        2.        更复杂的回测框架：支持不同的市场状态、交易费用、滑点等因素。
        3.        风险控制：通过VaR等风险管理工具来进一步完善资金管理。

目前的代码已经能够进行基础的资金分配与交易操作，并且通过回测评估交易策略的表现。如果有进一步的需求或修改，我会继续调整和优化代码！

模拟数据：创建一个日期范围，并生成一个波动的价格折线
np.random.seed(42)
dates = pd.date_range(start="2024-01-01", end="2024-12-31", freq="D")
price = np.cumsum(np.random.randn(len(dates))) + 100  # 累积随机波动，价格从100开始

模拟交易信号（Signal 1: 牛市，Signal 2: 震荡区间突破，Signal 3: 顶部/底部捕捉）
signals = {
    'Signal 1 Buy': np.random.choice([0, 1], size=len(dates), p=[0.8, 0.2]),  # Signal 1: 买入
    'Signal 1 Sell': np.random.choice([0, 1], size=len(dates), p=[0.9, 0.1]),  # Signal 1: 卖出
    'Signal 2 Buy': np.random.choice([0, 1], size=len(dates), p=[0.8, 0.2]),  # Signal 2: 买入
    'Signal 2 Sell': np.random.choice([0, 1], size=len(dates), p=[0.9, 0.1]),  # Signal 2: 卖出
    'Signal 3 Buy': np.random.choice([0, 1], size=len(dates), p=[0.85, 0.15]),  # Signal 3: 买入
    'Signal 3 Sell': np.random.choice([0, 1], size=len(dates), p=[0.9, 0.1])   # Signal 3: 卖出
}

将信号应用到数据上
signal_1_buy_dates = dates[signals['Signal 1 Buy'] == 1]
signal_1_sell_dates = dates[signals['Signal 1 Sell'] == 1]
signal_2_buy_dates = dates[signals['Signal 2 Buy'] == 1]
signal_2_sell_dates = dates[signals['Signal 2 Sell'] == 1]
signal_3_buy_dates = dates[signals['Signal 3 Buy'] == 1]
signal_3_sell_dates = dates[signals['Signal 3 Sell'] == 1]

回测结果：模拟收益变化（假设每次信号触发都进行买入并获得10个单位的收益，卖出时收益回落）
backtest_returns = np.zeros(len(dates))
for i, date in enumerate(dates):
    if date in signal_1_buy_dates:
        backtest_returns[i] = 10  # 信号-1买入
    elif date in signal_1_sell_dates:
        backtest_returns[i] = -5  # 信号-1卖出
    elif date in signal_2_buy_dates:
        backtest_returns[i] = 8   # 信号-2买入
    elif date in signal_2_sell_dates:
        backtest_returns[i] = -4  # 信号-2卖出
    elif date in signal_3_buy_dates:
        backtest_returns[i] = 6   # 信号-3买入
    elif date in signal_3_sell_dates:
        backtest_returns[i] = -3  # 信号-3卖出

累计回测收益
cumulative_returns = np.cumsum(backtest_returns)

可视化：价格曲线 + 信号标注 + 回测结果
plt.figure(figsize=(14, 8))

绘制价格折线
plt.subplot(2, 1, 1)
plt.plot(dates, price, label="Price", color='blue')
plt.scatter(signal_1_buy_dates, price[signals['Signal 1 Buy'] == 1], color='green', label="Signal 1 Buy (Bull Market)", marker='^', s=100)
plt.scatter(signal_1_sell_dates, price[signals['Signal 1 Sell'] == 1], color='darkgreen', label="Signal 1 Sell", marker='v', s=100)
plt.scatter(signal_2_buy_dates, price[signals['Signal 2 Buy'] == 1], color='orange', label="Signal 2 Buy (Reversal)", marker='^', s=100)
plt.scatter(signal_2_sell_dates, price[signals['Signal 2 Sell'] == 1], color='darkorange', label="Signal 2 Sell", marker='v', s=100)
plt.scatter(signal_3_buy_dates, price[signals['Signal 3 Buy'] == 1], color='red', label="Signal 3 Buy (Top/Bottom)", marker='^', s=100)
plt.scatter(signal_3_sell_dates, price[signals['Signal 3 Sell'] == 1], color='darkred', label="Signal 3 Sell", marker='v', s=100)
plt.title("Simulated Price with Buy and Sell Trading Signals")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend(loc="best")
plt.grid(True)

绘制回测收益曲线
plt.subplot(2, 1, 2)
plt.plot(dates, cumulative_returns, label="Cumulative Returns", color='purple')
plt.title("Backtest Cumulative Returns")
plt.xlabel("Date")
plt.ylabel("Cumulative Returns")
plt.legend(loc="best")
plt.grid(True)

显示图表
plt.tight_layout()
plt.show()
"""

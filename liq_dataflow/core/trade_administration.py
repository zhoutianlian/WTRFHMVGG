
class FundPool:
    """
    Fund Pool Administration System
    includes cash and position market value
    support adjust fund pool ratio dynamically
    manage the cash and position total value, update the balance

    get from Biance Account or Local
    """
    def __init__(self, initial_cash, initial_position_value):
        self.cash = initial_cash  # 初始现金池
        self.position_value = initial_position_value  # 初始持仓市值池
        self.total_value = initial_cash + initial_position_value  # 总资金池

    def update_total_value(self):
        """update fund pool total value"""
        self.total_value = self.cash + self.position_value

    def adjust_cash(self, amount):
        """adjust cash pool balance, while executing buy or sell"""
        self.cash += amount
        self.update_total_value()

    def adjust_position_value(self, amount):
        """adjust position pool shares"""
        self.position_value += amount
        self.update_total_value()

    def get_cash(self):
        """get current cash pool balance"""
        return self.cash

    def get_position_value(self):
        """get current position pool value"""
        return self.position_value

    def get_total_value(self):
        """获取当前总资金池余额"""
        return self.total_value


# usage
# fund_pool = FundPool(initial_cash=10000, initial_position_value=5000)
# print(f"Initial Total Value: {fund_pool.get_total_value()}")


class PositionAllocation:
    """
    Position Allocation & cash management
    allocate cash according to the priority of the signal
    adjust position allocation according to signal and market status dynamically
    priority of signal: L1, L2, L3

    signal_weights
    define the corresponding priority and position percentage of each signal
    allocate_position
    """
    def __init__(self, fund_pool):
        self.fund_pool = fund_pool
        self.signal_weights = {
            'signal_1': 0.9,  # 信号-1占100%的仓位
            'signal_2': 0.4,  # 信号-2占50%的仓位
            'signal_3': 0.4,   # 信号-3占30%的仓位
            'signal_3_sub': 0.1
        }

    def allocate_position(self, signal):
        """
        allocate cash according to the priority of the signal
        prompt insufficient cash if there is not enough remaining cash
        """
        if signal not in self.signal_weights:
            print(f"[WARNING] Invalid signal: {signal}")
            return None
        allocation_percentage = self.signal_weights[signal]
        total_cash = self.fund_pool.get_cash()
        total_value = self.fund_pool.get_total_value()
        # 根据总资金池和现金池计算买入的资金量
        allocation_amount = total_value * allocation_percentage
        if allocation_amount <= total_cash:
            self.fund_pool.adjust_position_value(-allocation_amount)  # 扣除现金池
            print(f"Allocated {allocation_amount} to {signal}.")
        else:
            print(f"Insufficient funds to allocate {allocation_amount} for {signal}.")

    def liquidate_position(self, signal):
        """
        retrieve cash according to the priority of the signal
        prompt insufficient cash if there is not enough remaining cash
        """
        if signal not in self.signal_weights:
            print(f"Invalid signal: {signal}")
            return None
        allocation_percentage = self.signal_weights[signal]
        total_position = self.fund_pool.get_position_value()
        total_value = self.fund_pool.get_total_value()
        # 根据总资金池和现金池计算买入的资金量
        allocation_amount = total_value * allocation_percentage
        if allocation_amount <= total_position:
            self.fund_pool.adjust_cash(-allocation_amount)  # 扣除现金池
            print(f"Allocated {allocation_amount} to {signal}.")
        else:
            print(f"Insufficient funds to allocate {allocation_amount} for {signal}.")

# usage
# position_allocator = PositionAllocation(fund_pool)
# position_allocator.allocate_position('signal_1')
# print(f"Remaining Cash: {fund_pool.get_cash()}")


class TradeStrategy:
    """
    Buy/Sell Strategy & cash calculation
    calculate the buy or sell capital according to signal, market status, fund pool status
    buy, call allocate_position to calculate position to buy
    sell, increase cash according to market value
    """
    def __init__(self, fund_pool, position_allocator):
        self.fund_pool = fund_pool
        self.position_allocator = position_allocator

    def buy(self, signal):
        print(f"Attempting to buy based on {signal}.")
        self.position_allocator.allocate_position(signal)

    def sell(self, signal, amount):
        total_value = self.fund_pool.get_total_value()
        if amount <= total_value:
            self.fund_pool.adjust_cash(amount)
            print(f"Sold {amount} worth of assets based on {signal}.")
        else:
            print(f"Not enough assets to sell {amount}.")


# usage
# trade_strategy = TradeStrategy(fund_pool, position_allocator)
# trade_strategy.buy('signal_2')
# trade_strategy.sell('signal_1', 2000)
# print(f"Remaining Cash After Sale: {fund_pool.get_cash()}")





class SignalConflictHandler:
    """
    信号冲突处理与优先级调整
    在信号冲突的情况下，我们可以根据市场的波动性调整信号的优先级，确保执行最高优先级的信号。

    SignalConflictHandler 类用于处理多个信号的冲突，按照信号的优先级顺序执行。
    """
    def __init__(self, fund_pool, position_allocator):
        self.fund_pool = fund_pool
        self.position_allocator = position_allocator

    def resolve_signal_conflict(self, signals):
        """处理多个信号的冲突，按优先级分配仓位"""
        signals.sort(key=lambda signal: self.position_allocator.signal_weights[signal], reverse=True)
        for signal in signals:
            print(f"Executing {signal}.")
            self.position_allocator.allocate_position(signal)

# usage
# signal_conflict_handler = SignalConflictHandler(fund_pool, position_allocator)
# signal_conflict_handler.resolve_signal_conflict(['signal_1', 'signal_2', 'signal_3'])


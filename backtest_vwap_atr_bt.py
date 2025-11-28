import backtrader as bt
import pandas as pd
import datetime
import math
import matplotlib.pyplot as plt

# ================= Configuration =================
class Config:
    DATA_FILE = 'US_ET/TSLL_US_Min_1_20240101_to_20251021.csv'
    START_DATE = '2024-06-10'
    END_DATE = '2025-10-20'
    TIMEFRAME_MINS = 5
    
    INITIAL_CAPITAL = 10000.0
    COMMISSION_RATE = 0.00024  # 0.0%
    LEVERAGE = 1.0  # 1.0 = 100% of Equity (No Margin), 4.0 = 400%
    
    # Strategy Params
    ATR_PERIOD = 14
    VOLUME_MA_PERIOD = 20
    MOMENTUM_LOOKBACK = 5
    
    VWAP_ENTRY_THRESHOLD = 0.003
    VOLUME_RATIO_THRESHOLD = 1.2
    
    STOP_LOSS_ATR_MULT = 2.0
    TAKE_PROFIT_ATR_MULT = 1.5
    VWAP_REVERSAL_THRESHOLD = 0.005
    
    TIME_STOP_MINUTES = 120
    MIN_HOLD_MINUTES = 5
    
    MAX_TRADES_PER_DAY = 10
    RISK_PER_TRADE_PCT = 0.01
    DAILY_LOSS_LIMIT = 300.0
    MAX_POSITION_PCT = 0.5
    
    ENTRY_START_TIME = datetime.time(9, 45)
    ENTRY_END_TIME = datetime.time(15, 30)
    FORCE_CLOSE_TIME = datetime.time(15, 50)

# ================= Custom Indicators =================
class IntradayVWAP(bt.Indicator):
    lines = ('vwap',)
    plotinfo = dict(subplot=False)
    
    def __init__(self):
        self.cum_pv = 0.0
        self.cum_vol = 0.0
        self.current_date = None

    def next(self):
        dt = self.data.datetime.date(0)
        
        if dt != self.current_date:
            self.cum_pv = 0.0
            self.cum_vol = 0.0
            self.current_date = dt
            
        price = (self.data.high[0] + self.data.low[0] + self.data.close[0]) / 3.0
        vol = self.data.volume[0]
        
        self.cum_pv += price * vol
        self.cum_vol += vol
        
        if self.cum_vol > 0:
            self.lines.vwap[0] = self.cum_pv / self.cum_vol
        else:
            self.lines.vwap[0] = price

class VolumeRatio(bt.Indicator):
    lines = ('vol_ratio',)
    params = (('period', 100),)
    
    def __init__(self):
        self.vol_ma = bt.indicators.SMA(self.data.volume, period=self.params.period)
        
    def next(self):
        if self.vol_ma[0] > 0:
            self.lines.vol_ratio[0] = self.data.volume[0] / self.vol_ma[0]
        else:
            self.lines.vol_ratio[0] = 1.0

# ================= Commission Scheme =================
class IBKRCommission(bt.CommInfoBase):
    """
    Simulates Interactive Brokers Fixed Pricing for US Stocks.
    - 0.005 USD per share
    - Min 1.00 USD per order
    - Max 1.0% of trade value
    """
    params = (
        ('stocklike', True),
        ('commtype', 0), # COMM_PER_UNIT
        ('percabs', True),
    )

    def _getcommission(self, size, price, pseudoexec):
        # Calculate commission based on size (shares)
        abs_size = abs(size)
        commission = abs_size * 0.005
        
        # Apply Minimum
        commission = max(commission, 1.0)
        
        # Apply Maximum (1% of trade value)
        trade_value = abs_size * price
        max_comm = trade_value * 0.01
        commission = min(commission, max_comm)
        
        return commission

# ================= Strategy =================
class VWAP_ATR_Strategy(bt.Strategy):
    params = dict(
        config=Config
    )

    def __init__(self):
        self.config = self.params.config
        
        # Indicators
        self.vwap = IntradayVWAP(self.data)
        self.atr = bt.indicators.EMA(bt.indicators.TrueRange(self.data), period=self.config.ATR_PERIOD)
        self.vol_ratio = VolumeRatio(self.data, period=self.config.VOLUME_MA_PERIOD)
        
        # State
        self.order = None
        self.stop_order = None
        self.take_profit_order = None
        
        self.entry_price = 0.0
        self.entry_time = None
        self.stop_price = 0.0
        self.target_price = 0.0
        
        # Daily Stats
        self.current_date = None
        self.daily_trades = 0
        self.daily_pnl = 0.0
        self.last_exit_time = None
        
        # Kelly Criterion Stats
        self.trading_days_history = set()
        self.closed_trades_pnl = []
        
        # Equity Curve
        self.equity_curve = []

    def log(self, txt, dt=None):
        dt = dt or self.data.datetime.datetime(0)
        # print(f'{dt.isoformat()}, {txt}') # Uncomment for verbose logging

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(f'BUY EXECUTED, Price: {order.executed.price:.2f}, Cost: {order.executed.value:.2f}, Comm: {order.executed.comm:.2f}')
            else:
                self.log(f'SELL EXECUTED, Price: {order.executed.price:.2f}, Cost: {order.executed.value:.2f}, Comm: {order.executed.comm:.2f}')
            
            # Update Daily PnL on Exit
            if self.position.size == 0: # Closed position
                pnl = order.executed.pnl
                self.daily_pnl += pnl
                self.last_exit_time = self.data.datetime.datetime(0)
                self.log(f'Trade Closed. PnL: {pnl:.2f}, Daily PnL: {self.daily_pnl:.2f}')

            self.bar_executed = len(self)

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log('Order Canceled/Margin/Rejected')

        self.order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return
        self.log(f'OPERATION PROFIT, GROSS {trade.pnl:.2f}, NET {trade.pnlcomm:.2f}')
        # Store date and pnl
        self.closed_trades_pnl.append({
            'date': trade.dtclose, # float format
            'pnl': trade.pnlcomm
        })

    def next(self):
        # Record Equity
        self.equity_curve.append((self.data.datetime.datetime(0), self.broker.getvalue()))

        # 1. Daily Reset
        dt = self.data.datetime.date(0)
        dtime = self.data.datetime.time(0)
        
        if dt != self.current_date:
            self.current_date = dt
            self.daily_trades = 0
            self.daily_pnl = 0.0
            self.trading_days_history.add(dt)
            self.log(f'--- NEW DAY {dt} ---')

        # 2. Check Daily Loss Limit
        if self.daily_pnl <= -self.config.DAILY_LOSS_LIMIT:
            if self.position:
                self.close()
            return

        # 3. Exit Logic
        if self.position:
            # Force Close at End of Day
            if dtime >= self.config.FORCE_CLOSE_TIME:
                self.close()
                return
            
            # Time Stop
            hold_mins = (self.data.datetime.datetime(0) - self.entry_time).total_seconds() / 60
            if hold_mins > self.config.TIME_STOP_MINUTES:
                # Check unrealized PnL %
                unrealized_pnl = (self.data.close[0] - self.entry_price) / self.entry_price
                if self.position.size < 0: # Short
                    unrealized_pnl = (self.entry_price - self.data.close[0]) / self.entry_price
                
                if unrealized_pnl < 0.005: # < 0.5% profit
                    self.close()
                    return

            # VWAP Reversal
            vwap_dev = (self.data.close[0] - self.vwap[0]) / self.vwap[0]
            if self.position.size > 0: # Long
                if vwap_dev < -self.config.VWAP_REVERSAL_THRESHOLD:
                    self.close()
            elif self.position.size < 0: # Short
                if vwap_dev > self.config.VWAP_REVERSAL_THRESHOLD:
                    self.close()
            
            # Stop Loss and Take Profit are handled by bracket orders or manual checks
            # Here we implement manual checks for flexibility if bracket orders fail or for simplicity
            # Actually, let's rely on the logic to close if price hits levels, 
            # but since we are in `next`, we are checking close of bar. 
            # Ideally we should have stop orders in the market.
            # For this implementation, I will use `close()` if conditions met at bar close 
            # to match the previous vectorbt/pandas logic which checked bar OHLC against levels.
            
            # Check High/Low against SL/TP
            if self.position.size > 0:
                if self.data.low[0] <= self.stop_price:
                    self.close() # Simulated Stop
                elif self.data.high[0] >= self.target_price:
                    self.close() # Simulated TP
            else:
                if self.data.high[0] >= self.stop_price:
                    self.close()
                elif self.data.low[0] <= self.target_price:
                    self.close()

            return

        # 4. Entry Logic
        # Check Time Window
        if not (self.config.ENTRY_START_TIME <= dtime <= self.config.ENTRY_END_TIME):
            return
            
        # Check Max Trades
        if self.daily_trades >= self.config.MAX_TRADES_PER_DAY:
            return
            
        # Check Cooling Off
        if self.last_exit_time:
            mins_since_exit = (self.data.datetime.datetime(0) - self.last_exit_time).total_seconds() / 60
            if mins_since_exit < self.config.MIN_HOLD_MINUTES:
                return

        # Check Pending Orders
        if self.order:
            return

        # Calculate Signals
        vwap_val = self.vwap[0]
        atr_val = self.atr[0]
        vol_ratio_val = self.vol_ratio[0]
        momentum_price = self.data.close[-self.config.MOMENTUM_LOOKBACK]
        
        vwap_dev = (self.data.close[0] - vwap_val) / vwap_val
        
        signal = 0 # 1 Long, -1 Short
        
        if (vwap_dev > self.config.VWAP_ENTRY_THRESHOLD and 
            vol_ratio_val > self.config.VOLUME_RATIO_THRESHOLD and 
            self.data.close[0] > momentum_price):
            signal = 1
            
        elif (vwap_dev < -self.config.VWAP_ENTRY_THRESHOLD and 
              vol_ratio_val > self.config.VOLUME_RATIO_THRESHOLD and 
              self.data.close[0] < momentum_price):
            signal = -1
            
        if signal != 0:
            # Position Sizing: Use Leverage from Config
            target_value = self.broker.getvalue() * self.config.LEVERAGE
            size = int(target_value / self.data.close[0])
            
            sl_dist = self.config.STOP_LOSS_ATR_MULT * atr_val
            if sl_dist <= 0: return
            
            if size <= 0: return
            
            self.entry_price = self.data.close[0]
            self.entry_time = self.data.datetime.datetime(0)
            
            if signal == 1:
                self.stop_price = self.entry_price - sl_dist
                self.target_price = self.entry_price + self.config.TAKE_PROFIT_ATR_MULT * atr_val
                self.order = self.buy(size=size)
            else:
                self.stop_price = self.entry_price + sl_dist
                self.target_price = self.entry_price - self.config.TAKE_PROFIT_ATR_MULT * atr_val
                self.order = self.sell(size=size)
                
            self.daily_trades += 1

# ================= Data Loader =================
def get_data():
    # Parse the CSV with pandas first to handle timestamp format easily
    df = pd.read_csv(Config.DATA_FILE)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    
    # Filter start date
    df = df[df.index >= Config.START_DATE]
    
    # Create Backtrader Data Feed
    data = bt.feeds.PandasData(
        dataname=df,
        open='open',
        high='high',
        low='low',
        close='close',
        volume='volume',
        openinterest=None
    )
    return data

# ================= Main =================
if __name__ == '__main__':
    cerebro = bt.Cerebro()
    
    # Add Strategy
    cerebro.addstrategy(VWAP_ATR_Strategy)
    
    # Add Data
    data = get_data()
    cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=Config.TIMEFRAME_MINS)
    
    # Broker Settings
    cerebro.broker.setcash(Config.INITIAL_CAPITAL)
    cerebro.broker.set_checksubmit(False)
    
    # Commission: IBKR Fixed
    cerebro.broker.addcommissioninfo(IBKRCommission())
    
    print(f'Starting Portfolio Value: {cerebro.broker.getvalue():.2f}')
    
    # Run
    results = cerebro.run()
    strat = results[0]
    
    print(f'Final Portfolio Value: {cerebro.broker.getvalue():.2f}')
    
    # Save and Plot Equity Curve
    equity_data = strat.equity_curve
    df_equity = pd.DataFrame(equity_data, columns=['timestamp', 'equity'])
    df_equity.to_csv('equity_curve_bt.csv', index=False)
    print("Equity curve data saved to equity_curve_bt.csv")
    
    plt.figure(figsize=(12, 6))
    plt.plot(df_equity['timestamp'], df_equity['equity'])
    plt.title('Strategy Equity Curve (1x Leverage)')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value ($)')
    plt.grid(True)
    plt.savefig('equity_curve_bt.png')
    print("Equity curve plot saved to equity_curve_bt.png")
    
    # ================= Rolling Metrics Analysis =================
    print("\nCalculating Rolling Metrics (30-day window)...")
    
    # Convert trade data to DataFrame
    trades_data = strat.closed_trades_pnl
    if not trades_data:
        print("No trades executed.")
    else:
        # Convert backtrader float dates to datetime
        trade_dates = [bt.num2date(t['date']) for t in trades_data]
        trade_pnls = [t['pnl'] for t in trades_data]
        
        df_trades = pd.DataFrame({'date': trade_dates, 'pnl': trade_pnls})
        df_trades['date'] = pd.to_datetime(df_trades['date']).dt.date
        df_trades.sort_values('date', inplace=True)
        
        # Get unique dates range
        start_date = df_trades['date'].min()
        end_date = df_trades['date'].max()
        all_dates = pd.date_range(start=start_date, end=end_date, freq='D').date
        
        rolling_metrics = []
        
        for current_date in all_dates:
            window_start = current_date - datetime.timedelta(days=29)
            
            # Filter trades in window [current_date - 29, current_date]
            mask = (df_trades['date'] >= window_start) & (df_trades['date'] <= current_date)
            window_trades = df_trades.loc[mask]
            
            if len(window_trades) > 0:
                wins = window_trades[window_trades['pnl'] > 0]['pnl']
                losses = window_trades[window_trades['pnl'] <= 0]['pnl']
                
                n_trades = len(window_trades)
                n_wins = len(wins)
                n_losses = len(losses)
                
                win_rate = n_wins / n_trades if n_trades > 0 else 0
                
                avg_win = wins.mean() if n_wins > 0 else 0
                avg_loss = abs(losses.mean()) if n_losses > 0 else 0
                
                # PnL Ratio (Avg Win / Avg Loss)
                pnl_ratio = avg_win / avg_loss if avg_loss > 0 else (avg_win if avg_win > 0 else 0)
                
                # Mathematical Expectation (Mean PnL)
                # E = (Win Rate * Avg Win) - (Loss Rate * Avg Loss) = Total PnL / N
                math_expect = window_trades['pnl'].mean()
                
                rolling_metrics.append({
                    'date': current_date,
                    'win_rate': win_rate,
                    'pnl_ratio': pnl_ratio,
                    'math_expect': math_expect,
                    'n_trades': n_trades
                })
        
        df_rolling = pd.DataFrame(rolling_metrics)
        
        if not df_rolling.empty:
            # Plot Rolling Metrics
            fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
            
            # Win Rate
            axes[0].plot(df_rolling['date'], df_rolling['win_rate'], color='blue', label='Win Rate')
            axes[0].axhline(0.5, color='gray', linestyle='--', alpha=0.5)
            axes[0].set_title('Rolling Win Rate (30-day)')
            axes[0].set_ylabel('Rate')
            axes[0].legend()
            axes[0].grid(True)
            
            # PnL Ratio
            axes[1].plot(df_rolling['date'], df_rolling['pnl_ratio'], color='green', label='PnL Ratio')
            axes[1].axhline(1.0, color='gray', linestyle='--', alpha=0.5)
            axes[1].set_title('Rolling PnL Ratio (Avg Win / Avg Loss)')
            axes[1].set_ylabel('Ratio')
            axes[1].legend()
            axes[1].grid(True)
            
            # Expectation
            axes[2].plot(df_rolling['date'], df_rolling['math_expect'], color='purple', label='Expectation ($)')
            axes[2].axhline(0, color='gray', linestyle='--', alpha=0.5)
            axes[2].set_title('Rolling Mathematical Expectation (Mean PnL per Trade)')
            axes[2].set_ylabel('Dollars')
            axes[2].legend()
            axes[2].grid(True)
            
            plt.tight_layout()
            plt.savefig('rolling_metrics.png')
            print("Rolling metrics plot saved to rolling_metrics.png")
            
            # Single Trade PnL Distribution
            plt.figure(figsize=(10, 6))
            plt.hist(df_trades['pnl'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
            plt.axvline(df_trades['pnl'].mean(), color='red', linestyle='dashed', linewidth=1, label=f"Mean: ${df_trades['pnl'].mean():.2f}")
            plt.title('Single Trade PnL Distribution')
            plt.xlabel('PnL ($)')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig('trade_pnl_dist.png')
            print("Trade PnL distribution plot saved to trade_pnl_dist.png")
            
            # Print Summary Stats
            print("\n=== Strategy Performance Summary ===")
            print(f"Total Trades: {len(df_trades)}")
            print(f"Overall Win Rate: {len(df_trades[df_trades['pnl']>0]) / len(df_trades):.2%}")
            print(f"Avg Win: ${df_trades[df_trades['pnl']>0]['pnl'].mean():.2f}")
            print(f"Avg Loss: ${df_trades[df_trades['pnl']<=0]['pnl'].mean():.2f}")
            print(f"Overall Expectation: ${df_trades['pnl'].mean():.2f}")

import backtrader as bt
import pandas as pd
import datetime
import random
import matplotlib.pyplot as plt
import numpy as np

# ================= Configuration =================
class Config:
    DATA_FILE = 'US_ET/TSLA_US_Min_1_20240101_to_20251021.csv'
    INITIAL_CAPITAL = 10000.0
    COMMISSION_RATE = 0.0  # 0.0%
    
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
    params = dict(config=Config)

    def __init__(self):
        self.config = self.params.config
        self.vwap = IntradayVWAP(self.data)
        self.atr = bt.indicators.EMA(bt.indicators.TrueRange(self.data), period=self.config.ATR_PERIOD)
        self.vol_ratio = VolumeRatio(self.data, period=self.config.VOLUME_MA_PERIOD)
        
        self.order = None
        self.entry_price = 0.0
        self.entry_time = None
        self.stop_price = 0.0
        self.target_price = 0.0
        
        self.current_date = None
        self.daily_trades = 0
        self.daily_pnl = 0.0
        self.last_exit_time = None

    def notify_order(self, order):
        if order.status in [order.Completed]:
            if order.isbuy():
                pass
            else:
                pass
            if self.position.size == 0:
                pnl = order.executed.pnl
                self.daily_pnl += pnl
                self.last_exit_time = self.data.datetime.datetime(0)
        self.order = None

    def next(self):
        dt = self.data.datetime.date(0)
        dtime = self.data.datetime.time(0)
        
        if dt != self.current_date:
            self.current_date = dt
            self.daily_trades = 0
            self.daily_pnl = 0.0

        if self.daily_pnl <= -self.config.DAILY_LOSS_LIMIT:
            if self.position: self.close()
            return

        if self.position:
            if dtime >= self.config.FORCE_CLOSE_TIME:
                self.close()
                return
            
            hold_mins = (self.data.datetime.datetime(0) - self.entry_time).total_seconds() / 60
            if hold_mins > self.config.TIME_STOP_MINUTES:
                unrealized_pnl = (self.data.close[0] - self.entry_price) / self.entry_price
                if self.position.size < 0: unrealized_pnl = (self.entry_price - self.data.close[0]) / self.entry_price
                if unrealized_pnl < 0.005:
                    self.close()
                    return

            vwap_dev = (self.data.close[0] - self.vwap[0]) / self.vwap[0]
            if self.position.size > 0:
                if vwap_dev < -self.config.VWAP_REVERSAL_THRESHOLD: self.close()
            elif self.position.size < 0:
                if vwap_dev > self.config.VWAP_REVERSAL_THRESHOLD: self.close()
            
            if self.position.size > 0:
                if self.data.low[0] <= self.stop_price: self.close()
                elif self.data.high[0] >= self.target_price: self.close()
            else:
                if self.data.high[0] >= self.stop_price: self.close()
                elif self.data.low[0] <= self.target_price: self.close()
            return

        if not (self.config.ENTRY_START_TIME <= dtime <= self.config.ENTRY_END_TIME): return
        if self.daily_trades >= self.config.MAX_TRADES_PER_DAY: return
        if self.last_exit_time:
            mins_since_exit = (self.data.datetime.datetime(0) - self.last_exit_time).total_seconds() / 60
            if mins_since_exit < self.config.MIN_HOLD_MINUTES: return
        if self.order: return

        vwap_val = self.vwap[0]
        atr_val = self.atr[0]
        vol_ratio_val = self.vol_ratio[0]
        momentum_price = self.data.close[-self.config.MOMENTUM_LOOKBACK]
        vwap_dev = (self.data.close[0] - vwap_val) / vwap_val
        
        signal = 0
        if (vwap_dev > self.config.VWAP_ENTRY_THRESHOLD and 
            vol_ratio_val > self.config.VOLUME_RATIO_THRESHOLD and 
            self.data.close[0] > momentum_price):
            signal = 1
        elif (vwap_dev < -self.config.VWAP_ENTRY_THRESHOLD and 
              vol_ratio_val > self.config.VOLUME_RATIO_THRESHOLD and 
              self.data.close[0] < momentum_price):
            signal = -1
            
        if signal != 0:
            target_value = self.broker.getvalue() * 1.0 # 1x Leverage (Full Position)
            size = int(target_value / self.data.close[0])
            sl_dist = self.config.STOP_LOSS_ATR_MULT * atr_val
            if sl_dist <= 0 or size <= 0: return
            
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

# ================= Monte Carlo Engine =================
def prepare_data():
    print("Loading and resampling data...")
    df = pd.read_csv(Config.DATA_FILE)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    df = df[df.index >= '2024-06-10']
    
    # Resample to 5min
    df_5min = df.resample('5min').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()
    
    return df_5min

def run_simulation(df_grouped, keys, iteration):
    # Shuffle keys
    random.shuffle(keys)
    
    # Reconstruct DataFrame
    shuffled_chunks = []
    
    # Synthetic start date
    current_time = pd.Timestamp('2024-01-01 09:30:00')
    
    for key in keys:
        chunk = df_grouped.get_group(key).copy()
        
        # Reset index to be continuous starting from current_time
        # We assume 5 min intervals
        n_rows = len(chunk)
        new_index = pd.date_range(start=current_time, periods=n_rows, freq='5min')
        chunk.index = new_index
        
        shuffled_chunks.append(chunk)
        
        # Move current_time to next day (add 1 day to start time of this chunk? No, just continue)
        # To simulate distinct days, we should probably jump to next day 09:30
        # But Backtrader handles gaps fine. Let's just add 1 day to the last timestamp
        last_ts = new_index[-1]
        current_time = last_ts + pd.Timedelta(days=1)
        # Reset to 09:30
        current_time = current_time.replace(hour=9, minute=30)

    df_shuffled = pd.concat(shuffled_chunks)
    
    # Run Backtest
    cerebro = bt.Cerebro()
    cerebro.addstrategy(VWAP_ATR_Strategy)
    
    data = bt.feeds.PandasData(dataname=df_shuffled)
    cerebro.adddata(data)
    
    cerebro.broker.setcash(Config.INITIAL_CAPITAL)
    cerebro.broker.set_checksubmit(False)
    cerebro.broker.addcommissioninfo(IBKRCommission())
    
    results = cerebro.run()
    final_value = cerebro.broker.getvalue()
    
    print(f"Sim {iteration}: ${final_value:.2f}")
    return final_value

if __name__ == '__main__':
    N_SIMULATIONS = 20
    
    df_5min = prepare_data()
    
    # Group by date
    df_5min['date'] = df_5min.index.date
    grouped = df_5min.groupby('date')
    keys = list(grouped.groups.keys())
    
    # Remove 'date' column for backtrader
    df_5min.drop(columns=['date'], inplace=True)
    
    print(f"Starting {N_SIMULATIONS} Monte Carlo simulations (Day Shuffling)...")
    
    results = []
    for i in range(N_SIMULATIONS):
        # Pass a copy of keys to shuffle
        res = run_simulation(grouped, list(keys), i+1)
        results.append(res)
        
    # Stats
    results = np.array(results)
    mean_res = np.mean(results)
    median_res = np.median(results)
    min_res = np.min(results)
    max_res = np.max(results)
    std_res = np.std(results)
    
    print("\n=== Monte Carlo Results ===")
    print(f"Mean Final Equity: ${mean_res:.2f}")
    print(f"Median Final Equity: ${median_res:.2f}")
    print(f"Min Final Equity: ${min_res:.2f}")
    print(f"Max Final Equity: ${max_res:.2f}")
    print(f"Std Dev: ${std_res:.2f}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.hist(results, bins=20, edgecolor='black', alpha=0.7)
    plt.axvline(mean_res, color='red', linestyle='dashed', linewidth=1, label=f'Mean: ${mean_res:.0f}')
    plt.axvline(Config.INITIAL_CAPITAL, color='green', linestyle='solid', linewidth=1, label='Initial Capital')
    plt.title(f'Monte Carlo Simulation (Day Shuffling) - {N_SIMULATIONS} Runs')
    plt.xlabel('Final Equity ($)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('monte_carlo_results.png')
    print("Saved plot to monte_carlo_results.png")

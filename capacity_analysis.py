import pandas as pd
import numpy as np
import os

files = [
    'US_ET/NVDA_US_Min_1_20240101_to_20251020.csv',
    'US_ET/TSLA_US_Min_1_20240101_to_20251021.csv'
]

base_path = '/Users/jingzhejiang/Desktop/VWAP'

print(f"{'Ticker':<10} | {'Avg Daily Vol ($)':<20} | {'Avg 5-min Vol ($)':<20} | {'Conservative Cap ($)':<20} | {'Aggressive Cap ($)':<20}")
print("-" * 100)

for rel_path in files:
    file_path = os.path.join(base_path, rel_path)
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue
        
    ticker = os.path.basename(rel_path).split('_')[0]
    
    # Load data
    df = pd.read_csv(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    
    # Filter for trading hours (09:30 - 16:00)
    df = df.between_time('09:30', '16:00')
    
    # Calculate Dollar Volume
    df['dollar_vol'] = df['close'] * df['volume']
    
    # Resample to Daily to get ADV
    daily_dollar_vol = df['dollar_vol'].resample('D').sum()
    avg_daily_dollar_vol = daily_dollar_vol[daily_dollar_vol > 0].mean()
    
    # Resample to 5-min to get Bar Volume
    # We only care about bars where we might trade (high volume bars)
    # But for general capacity, average 5-min volume is a good baseline
    # Or better: Average 5-min volume during the strategy's active window (09:45 - 15:30)
    df_active = df.between_time('09:45', '15:30')
    min5_dollar_vol = df_active['dollar_vol'].resample('5min').sum()
    avg_min5_dollar_vol = min5_dollar_vol[min5_dollar_vol > 0].mean()
    
    # Capacity Estimation Rules:
    # Conservative: 0.1% of Daily Volume OR 1% of 5-min Bar Volume (whichever is lower usually, but here we focus on execution)
    # Execution Constraint: We want to enter/exit within 1 bar (5 mins) without moving price.
    # Rule of thumb: Order size < 1% of Bar Volume to have minimal impact.
    # Rule of thumb: Order size < 5% of Bar Volume is aggressive limit.
    
    conservative_cap = avg_min5_dollar_vol * 0.01
    aggressive_cap = avg_min5_dollar_vol * 0.05
    
    print(f"{ticker:<10} | ${avg_daily_dollar_vol/1e6:>9.2f} M          | ${avg_min5_dollar_vol/1e6:>9.2f} M          | ${conservative_cap/1e3:>9.0f} K          | ${aggressive_cap/1e3:>9.0f} K")

print("\nNote:")
print("1. Avg Daily Vol ($): Average Dollar Volume traded per day.")
print("2. Avg 5-min Vol ($): Average Dollar Volume traded per 5-minute bar (09:45-15:30).")
print("3. Conservative Cap: 1% of 5-min Volume (Minimal Slippage).")
print("4. Aggressive Cap: 5% of 5-min Volume (Noticeable Slippage).")

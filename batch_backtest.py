import backtrader as bt
import pandas as pd
import datetime
import os
import sys

# Import the strategy and config
# Ensure the current directory is in path
sys.path.append('/Users/jingzhejiang/Desktop/VWAP')
from backtest_vwap_atr_bt import VWAP_ATR_Strategy, Config, get_data, IBKRCommission

# List of files to test
files = [
    'US_ET/NVDA_US_Min_1_20240101_to_20251020.csv',
    'US_ET/QQQ_US_Min_1_20240101_to_20251020.csv',
    'US_ET/SOXL_US_Min_1_20240101_to_20251020.csv',
    'US_ET/SOXS_US_Min_1_20240101_to_20251020.csv',
    'US_ET/TQQQ_US_Min_1_20240101_to_20251020.csv',
    'US_ET/TSLA_US_Min_1_20240101_to_20251021.csv',
    'US_ET/TSLL_US_Min_1_20240101_to_20251021.csv',
    'US_ET/TSM_US_Min_1_20240101_to_20251021.csv'
]

base_path = '/Users/jingzhejiang/Desktop/VWAP'

print(f"{'Ticker':<10} | {'Total Return':<12} | {'Win Rate':<10} | {'Trades':<8} | {'Sharpe':<8} | {'Max DD':<8}")
print("-" * 75)

for rel_path in files:
    file_path = os.path.join(base_path, rel_path)
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue
        
    ticker = os.path.basename(rel_path).split('_')[0]
    
    # Update Config
    Config.DATA_FILE = file_path
    
    # Setup Cerebro
    cerebro = bt.Cerebro()
    cerebro.addstrategy(VWAP_ATR_Strategy)
    
    try:
        data = get_data()
        cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=Config.TIMEFRAME_MINS)
        
        cerebro.broker.setcash(Config.INITIAL_CAPITAL)
        cerebro.broker.addcommissioninfo(IBKRCommission())
        
        # Add analyzers
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', timeframe=bt.TimeFrame.Days, compression=1, riskfreerate=0.0)
        
        # Run
        results = cerebro.run()
        strat = results[0]
        
        # Extract Metrics
        portfolio_value = cerebro.broker.getvalue()
        total_return_pct = (portfolio_value - Config.INITIAL_CAPITAL) / Config.INITIAL_CAPITAL * 100
        
        trade_analysis = strat.analyzers.trades.get_analysis()
        total_trades = trade_analysis.total.closed if 'total' in trade_analysis else 0
        win_rate = (trade_analysis.won.total / total_trades * 100) if total_trades > 0 else 0
        
        dd_analysis = strat.analyzers.drawdown.get_analysis()
        max_dd = dd_analysis.max.drawdown if 'max' in dd_analysis else 0
        
        sharpe_analysis = strat.analyzers.sharpe.get_analysis()
        sharpe = sharpe_analysis['sharperatio'] if sharpe_analysis['sharperatio'] is not None else 0
        
        print(f"{ticker:<10} | {total_return_pct:>11.2f}% | {win_rate:>9.2f}% | {total_trades:>8} | {sharpe:>8.2f} | {max_dd:>7.2f}%")
        
    except Exception as e:
        print(f"Error processing {ticker}: {e}")

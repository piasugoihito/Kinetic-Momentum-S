import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# srcディレクトリをパスに追加
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from kalman_filter import VolumeWeightedKalman
from optimizer import SStockOptimizer
from data_loader import DataLoader

class BacktestEngine:
    def __init__(self, initial_cash=500000, universe=None, base_R=5.0, Q_var=0.01):
        self.initial_cash = initial_cash
        self.universe = universe if universe else ["7013.T", "7203.T", "8306.T", "9432.T", "6758.T"]
        self.base_R = base_R
        self.Q_var = Q_var
        self.loader = DataLoader()
        self.optimizer = SStockOptimizer(total_cash=initial_cash)
        self.history = []

    def run(self, start_date="2023-01-01", end_date=None):
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
            
        print(f"Fetching data for universe: {self.universe}...")
        raw_data = self.loader.fetch_stock_data(self.universe, period="max")
        
        # 月末の日付リストを取得
        all_dates = raw_data.index
        try:
            monthly_dates = raw_data.resample('BME').last().index
        except ValueError:
            monthly_dates = raw_data.resample('BM').last().index
        monthly_dates = [d for d in monthly_dates if d >= pd.to_datetime(start_date) and d <= pd.to_datetime(end_date)]
        
        current_cash = self.initial_cash
        current_portfolio = pd.DataFrame()
        
        print(f"Starting backtest from {monthly_dates[0].date()} to {monthly_dates[-1].date()}...")
        
        for i, date in enumerate(monthly_dates):
            # その時点までのデータを取得
            current_data_slice = raw_data[:date]
            
            processed_results = []
            for ticker in self.universe:
                prices, volumes = self.loader.get_ticker_series(current_data_slice, ticker)
                if prices is None or len(prices) < 30:
                    continue
                
                # カルマンフィルタ適用
                vw_kalman = VolumeWeightedKalman(base_R=self.base_R, Q_var=self.Q_var)
                kalman_df = vw_kalman.batch_process(prices, volumes)
                
                latest_vel = kalman_df['velocity'].iloc[-1]
                volatility = pd.Series(prices).pct_change().tail(20).std()
                
                processed_results.append({
                    'ticker': ticker,
                    'price': float(prices[-1]),
                    'velocity': latest_vel,
                    'volatility': volatility
                })
            
            # 現在のポートフォリオの時価評価
            if not current_portfolio.empty:
                current_invested_value = 0
                for _, row in current_portfolio.iterrows():
                    ticker = row['ticker']
                    # その日の終値を取得
                    p, _ = self.loader.get_ticker_series(current_data_slice, ticker)
                    current_invested_value += p[-1] * row['quantity']
                current_total = current_cash + current_invested_value
            else:
                current_total = current_cash

            # ポートフォリオ再構築
            self.optimizer.total_cash = current_total
            new_portfolio, remaining_cash = self.optimizer.optimize(pd.DataFrame(processed_results))
            
            total_value = current_total
            current_cash = remaining_cash
            current_portfolio = new_portfolio
            
            self.history.append({
                'date': date,
                'total_value': total_value,
                'cash': remaining_cash,
                'invested': total_value - remaining_cash,
                'n_stocks': len(new_portfolio) if not new_portfolio.empty else 0
            })
            
            if i % 3 == 0 or i == len(monthly_dates) - 1:
                print(f"[{date.date()}] Total Value: {total_value:,.0f} JPY | Stocks: {len(new_portfolio)}")

        return pd.DataFrame(self.history)

    def plot_results(self, history_df):
        plt.figure(figsize=(12, 6))
        plt.plot(history_df['date'], history_df['total_value'], label='Kinetic-Momentum-S', color='blue', linewidth=2)
        plt.axhline(self.initial_cash, color='red', linestyle='--', alpha=0.5, label='Initial Cash')
        
        plt.title('Backtest Result: Equity Curve')
        plt.xlabel('Date')
        plt.ylabel('Total Asset Value (JPY)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        output_path = '/home/ubuntu/backtest_equity_curve.png'
        plt.savefig(output_path)
        print(f"Chart saved to {output_path}")
        return output_path

if __name__ == "__main__":
    # テスト実行
    engine = BacktestEngine(universe=["7013.T", "7203.T", "8306.T", "9432.T", "6758.T", "8035.T", "9101.T", "8316.T", "4063.T", "6501.T"])
    history = engine.run(start_date="2023-01-01")
    engine.plot_results(history)
    
    # 最終統計
    final_val = history['total_value'].iloc[-1]
    total_return = (final_val / 500000 - 1) * 100
    print(f"\n--- Backtest Summary ---")
    print(f"Initial Investment: 500,000 JPY")
    print(f"Final Asset Value: {final_val:,.0f} JPY")
    print(f"Total Return: {total_return:.2f}%")

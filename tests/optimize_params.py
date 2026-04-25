import sys
import os
import pandas as pd
import numpy as np
from itertools import product

# srcディレクトリをパスに追加
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from backtest_engine import BacktestEngine

def grid_search():
    # 探索範囲
    base_Rs = [1.0, 5.0, 10.0]
    Q_vars = [0.001, 0.01, 0.1]
    
    universe = ["7013.T", "7203.T", "8306.T", "9432.T", "6758.T"]
    best_sharpe = -np.inf
    best_params = None
    
    results = []
    
    print("Starting Grid Search for Q and R...")
    
    for r, q in product(base_Rs, Q_vars):
        print(f"Testing R={r}, Q={q}...")
        
        # エンジンの初期化
        engine = BacktestEngine(universe=universe, base_R=r, Q_var=q)
        
        history = engine.run(start_date="2023-01-01")
        
        # シャープレシオの計算
        returns = history['total_value'].pct_change().dropna()
        if len(returns) > 0:
            sharpe = np.sqrt(12) * returns.mean() / (returns.std() + 1e-9)
        else:
            sharpe = -1
            
        results.append({'R': r, 'Q': q, 'Sharpe': sharpe, 'Return': (history['total_value'].iloc[-1]/500000 - 1)*100})
        
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_params = (r, q)
            
    print(f"\nBest Params: R={best_params[0]}, Q={best_params[1]} | Sharpe: {best_sharpe:.4f}")
    return pd.DataFrame(results)

if __name__ == "__main__":
    res_df = grid_search()
    print(res_df)

import json
import os
from data_loader import DataLoader
from kalman_filter import VolumeWeightedKalman
from optimizer import SStockOptimizer
import pandas as pd

def lambda_handler(event, context):
    """
    AWS Lambda エントリポイント
    月1回の定期実行を想定し、ポートフォリオの再構築案を生成する。
    """
    # 1. 設定の読み込み
    total_cash = float(os.environ.get('TOTAL_CASH', 500000))
    universe = event.get('universe', ["7013.T", "7203.T", "8306.T", "9432.T", "6758.T"])
    
    # 2. データ取得
    loader = DataLoader()
    raw_data = loader.fetch_stock_data(universe)
    
    processed_results = []
    
    # 3. 各銘柄のカルマン速度推定
    for ticker in universe:
        prices, volumes = loader.get_ticker_series(raw_data, ticker)
        if prices is None or len(prices) < 20:
            continue
            
        vw_kalman = VolumeWeightedKalman()
        kalman_df = vw_kalman.batch_process(prices, volumes)
        
        latest_vel = kalman_df['velocity'].iloc[-1]
        # 簡易的なボラティリティ算出 (直近20日の標準偏差)
        volatility = pd.Series(prices).pct_change().tail(20).std()
        
        processed_results.append({
            'ticker': ticker,
            'price': float(prices[-1]),
            'velocity': latest_vel,
            'volatility': volatility
        })
    
    # 4. ポートフォリオ最適化
    optimizer = SStockOptimizer(total_cash=total_cash)
    portfolio, remaining = optimizer.optimize(pd.DataFrame(processed_results))
    
    # 5. 結果の整形 (通知用)
    result_summary = {
        "status": "success",
        "total_cash": total_cash,
        "invested": float(portfolio['investment'].sum()) if not portfolio.empty else 0,
        "remaining": float(remaining),
        "portfolio": portfolio.to_dict(orient='records') if not portfolio.empty else []
    }
    
    print(json.dumps(result_summary, indent=2))
    
    return {
        'statusCode': 200,
        'body': json.dumps(result_summary)
    }

if __name__ == "__main__":
    # ローカルテスト用
    test_event = {"universe": ["7013.T", "7203.T", "8306.T", "9432.T", "6758.T"]}
    lambda_handler(test_event, None)

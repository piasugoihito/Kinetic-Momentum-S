import json
import os
from data_loader import DataLoader
from kalman_filter import VolumeWeightedKalman
from optimizer import SStockOptimizer
from performance_tracker import PerformanceTracker
import pandas as pd
import boto3
from botocore.exceptions import ClientError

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
    
    # 5. パフォーマンス計測と履歴記録
    s3 = boto3.client('s3')
    bucket = os.environ.get('S3_BUCKET', 'kinetic-momentum-s-storage')
    history_key = 'history/performance_history.csv'
    state_key = 'state/last_total_value.json'
    
    # 前回の総資産額を読み込み
    previous_total_value = total_cash # デフォルトは初期資金
    try:
        response = s3.get_object(Bucket=bucket, Key=state_key)
        state = json.loads(response['Body'].read().decode('utf-8'))
        previous_total_value = state.get('last_total_value', total_cash)
    except ClientError:
        print("No previous state found. Using initial cash.")

    tracker = PerformanceTracker()
    monthly_report = tracker.generate_report(portfolio, remaining, previous_total_value)
    
    # 履歴をS3に保存 (Lambda環境のみ)
    if os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
        tracker.save_history_to_s3(monthly_report, s3, bucket, history_key)
        # 最新の総資産額を保存
        s3.put_object(
            Bucket=bucket, 
            Key=state_key, 
            Body=json.dumps({'last_total_value': monthly_report['total_value']})
        )

    # 6. 結果の整形 (通知用)
    result_summary = {
        "status": "success",
        "report_date": monthly_report['date'],
        "performance": {
            "monthly_return_pct": monthly_report['monthly_return_pct'],
            "profit_loss_amt": monthly_report['profit_loss_amt'],
            "total_value": monthly_report['total_value']
        },
        "allocation": {
            "invested": monthly_report['invested_value'],
            "cash_remaining": monthly_report['cash_remaining']
        },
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

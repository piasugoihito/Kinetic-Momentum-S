import pandas as pd
from datetime import datetime

class PerformanceTracker:
    """
    月次の運用成績を計測・記録するモジュール
    """
    def __init__(self, history_file_path=None):
        self.history_file_path = history_file_path

    def calculate_monthly_performance(self, current_total_value, previous_total_value):
        """
        月次騰落率と損益額を算出する
        """
        if previous_total_value == 0:
            return 0.0, 0.0
        
        profit_loss = current_total_value - previous_total_value
        monthly_return = (profit_loss / previous_total_value) * 100
        
        return monthly_return, profit_loss

    def generate_report(self, portfolio, cash_remaining, previous_total_value):
        """
        詳細な月次レポートを生成する
        """
        current_invested = portfolio['investment'].sum() if not portfolio.empty else 0
        current_total_value = current_invested + cash_remaining
        
        monthly_return, profit_loss = self.calculate_monthly_performance(
            current_total_value, previous_total_value
        )
        
        report = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "total_value": float(current_total_value),
            "invested_value": float(current_invested),
            "cash_remaining": float(cash_remaining),
            "monthly_return_pct": float(monthly_return),
            "profit_loss_amt": float(profit_loss),
            "stock_count": len(portfolio) if not portfolio.empty else 0
        }
        
        return report

    def save_history_to_s3(self, report, s3_client, bucket, key):
        """
        S3上のCSV履歴ファイルにレポートを追記する
        (Lambda環境での動作を想定)
        """
        try:
            # 既存の履歴を読み込み
            response = s3_client.get_object(Bucket=bucket, Key=key)
            history_df = pd.read_csv(response['Body'])
        except Exception:
            # ファイルが存在しない場合は新規作成
            history_df = pd.DataFrame()

        new_record = pd.DataFrame([report])
        history_df = pd.concat([history_df, new_record], ignore_index=True)
        
        # S3に書き戻し
        csv_buffer = history_df.to_csv(index=False)
        s3_client.put_object(Bucket=bucket, Key=key, Body=csv_buffer)
        
        return history_df

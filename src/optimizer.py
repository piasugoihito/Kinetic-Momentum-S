import pandas as pd
import numpy as np

class SStockOptimizer:
    """
    S株（単元未満株）向けのポートフォリオ最適化エンジン
    ビンパッキング・アルゴリズムを用いて、少額資金を1株単位で最適配分する。
    """
    def __init__(self, total_cash=500000, max_stocks=10):
        self.total_cash = total_cash
        self.max_stocks = max_stocks

    def optimize(self, stock_data):
        """
        stock_data: DataFrame [ticker, price, velocity, volatility]
        """
        df = stock_data.copy()
        
        # 1. 絶対的モメンタム・ガード
        # 速度がマイナスの銘柄は投資対象から除外（キャッシュ化）
        eligible_stocks = df[df['velocity'] > 0].copy()
        
        if eligible_stocks.empty:
            return pd.DataFrame(), self.total_cash
        
        # 2. リスクパリティ（ボラティリティの逆数）によるウェイト計算
        eligible_stocks['inv_vol'] = 1.0 / (eligible_stocks['volatility'] + 1e-9)
        total_inv_vol = eligible_stocks['inv_vol'].sum()
        eligible_stocks['target_weight'] = eligible_stocks['inv_vol'] / total_inv_vol
        
        # 3. ビンパッキング（1株単位の購入数量算出）
        # 予算 = 総資金 * ウェイト
        # 数量 = floor(予算 / 価格)
        eligible_stocks['quantity'] = np.floor(
            (self.total_cash * eligible_stocks['target_weight']) / eligible_stocks['price']
        )
        
        # 4. 投資額と残金の計算
        eligible_stocks['investment'] = eligible_stocks['quantity'] * eligible_stocks['price']
        total_invested = eligible_stocks['investment'].sum()
        cash_remaining = self.total_cash - total_invested
        
        return eligible_stocks.sort_values('velocity', ascending=False).head(self.max_stocks), cash_remaining

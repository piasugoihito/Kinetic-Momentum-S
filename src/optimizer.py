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
        # 速度がプラスの銘柄を優先。候補が少なすぎる場合は閾値を調整。
        eligible_stocks = df[df['velocity'] > -1.0].copy()
        
        if eligible_stocks.empty:
            return pd.DataFrame(), self.total_cash
        
        # 2. 均等配分をベースに、上位銘柄に限定
        # 10銘柄あれば各10%
        num_eligible = len(eligible_stocks)
        eligible_stocks['target_weight'] = 1.0 / num_eligible
        
        # 3. ビンパッキング（1株単位の購入数量算出）
        # 1銘柄あたりの最大投資額を制限（例：総資金の15%）
        max_weight = 0.15
        if num_eligible * max_weight > 1.0:
            eligible_stocks['target_weight'] = max_weight
        else:
            # 銘柄数が少ない場合でも、1銘柄に集中させない
            eligible_stocks['target_weight'] = np.minimum(eligible_stocks['target_weight'], max_weight)
        
        # 残りのウェイトを計算（キャッシュとして残る）
        total_target_weight = eligible_stocks['target_weight'].sum()

        eligible_stocks['quantity'] = np.floor(
            (self.total_cash * eligible_stocks['target_weight']) / eligible_stocks['price']
        )
        
        # 4. 投資額と残金の計算
        eligible_stocks['investment'] = eligible_stocks['quantity'] * eligible_stocks['price']
        total_invested = eligible_stocks['investment'].sum()
        cash_remaining = self.total_cash - total_invested
        
        return eligible_stocks.sort_values('velocity', ascending=False).head(self.max_stocks), cash_remaining

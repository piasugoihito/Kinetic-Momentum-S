import numpy as np
import pandas as pd
from filterpy.kalman import KalmanFilter

class VolumeWeightedKalman:
    """
    出来高加重カルマンフィルタ (VW-Kalman)
    観測ノイズ R を出来高の逆数に連動させ、トレンドの信頼性を評価する。
    """
    def __init__(self, base_R=5.0, Q_var=0.01):
        self.base_R = base_R
        self.Q_var = Q_var
        # 状態変数を3次元に拡張: [価格, 速度, 加速度]
        self.kf = KalmanFilter(dim_x=3, dim_z=1)
        
        # 状態遷移行列
        # p_t = p_{t-1} + v_{t-1} + 0.5 * a_{t-1}
        # v_t = v_{t-1} + a_{t-1}
        # a_t = a_{t-1}
        self.kf.F = np.array([[1., 1., 0.5],
                              [0., 1., 1.],
                              [0., 0., 1.]])
        
        # 観測行列 (価格のみを観測)
        self.kf.H = np.array([[1., 0., 0.]])
        
        # 状態共分散行列 (初期値)
        self.kf.P *= 1000.
        
        # プロセスノイズ共分散
        self.kf.Q = np.eye(3) * Q_var

    def update(self, price, volume, avg_volume, prev_price=None):
        """
        最新の価格と出来高で状態を更新する
        """
        # 出来高による観測ノイズRの動的調整
        vol_factor = avg_volume / (volume + 1e-9)
        
        # 出来高ダイバージェンス・ロジック:
        # 価格が下がっているが、出来高が極端に少ない（平均の半分以下）場合、
        # その下落を「ノイズ」として扱い、Rを極大化して無視する
        is_low_volume_drop = False
        if prev_price and price < prev_price and volume < (avg_volume * 0.5):
            current_R = self.base_R * 100.0 # 観測値をほぼ無視
            is_low_volume_drop = True
        else:
            current_R = self.base_R * max(0.1, min(10, vol_factor))
        
        self.kf.R = current_R
        self.kf.predict()
        self.kf.update(float(price))
        
        return {
            'position': float(self.kf.x[0, 0]),
            'velocity': float(self.kf.x[1, 0]),
            'acceleration': float(self.kf.x[2, 0]),
            'R': current_R,
            'is_divergence': is_low_volume_drop
        }

    def batch_process(self, prices, volumes):
        """
        一連のデータに対してフィルタを適用する
        """
        avg_volumes = pd.Series(volumes).rolling(20).mean().bfill().values
        
        # 初期状態の設定 [価格, 速度, 加速度]
        self.kf.x = np.array([[float(prices[0])], [0.], [0.]])
        
        results = []
        prev_p = None
        for p, v, av in zip(prices, volumes, avg_volumes):
            res = self.update(p, v, av, prev_p)
            results.append(res)
            prev_p = p
            
        return pd.DataFrame(results)

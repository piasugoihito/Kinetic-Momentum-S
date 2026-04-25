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
        self.kf = KalmanFilter(dim_x=2, dim_z=1)
        
        # 状態遷移行列 (位置 = 前の位置 + 速度, 速度 = 前の速度)
        self.kf.F = np.array([[1., 1.],
                              [0., 1.]])
        
        # 観測行列 (位置のみを観測)
        self.kf.H = np.array([[1., 0.]])
        
        # 状態共分散行列 (初期値)
        self.kf.P *= 1000.
        
        # プロセスノイズ共分散
        self.kf.Q = np.array([[Q_var, Q_var],
                              [Q_var, Q_var]])

    def update(self, price, volume, avg_volume):
        """
        最新の価格と出来高で状態を更新する
        """
        # 出来高による観測ノイズRの動的調整
        # 出来高が平均より多ければRを小さく（信頼度を高く）する
        vol_factor = avg_volume / (volume + 1e-9)
        current_R = self.base_R * max(0.1, min(10, vol_factor))
        
        self.kf.R = current_R
        self.kf.predict()
        self.kf.update(float(price))
        
        return {
            'position': float(self.kf.x[0, 0]),
            'velocity': float(self.kf.x[1, 0]),
            'R': current_R
        }

    def batch_process(self, prices, volumes):
        """
        一連のデータに対してフィルタを適用する
        """
        avg_volumes = pd.Series(volumes).rolling(20).mean().bfill().values
        
        # 初期状態の設定
        self.kf.x = np.array([[float(prices[0])], [0.]])
        
        results = []
        for p, v, av in zip(prices, volumes, avg_volumes):
            res = self.update(p, v, av)
            results.append(res)
            
        return pd.DataFrame(results)

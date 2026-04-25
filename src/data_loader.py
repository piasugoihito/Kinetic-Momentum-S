import yfinance as yf
import pandas as pd

class DataLoader:
    """
    市場データの取得と前処理を担うモジュール
    """
    @staticmethod
    def fetch_stock_data(tickers, period="1y"):
        """
        yfinanceを用いて複数銘柄のデータを一括取得する
        """
        data = yf.download(tickers, period=period, group_by='ticker')
        return data

    @staticmethod
    def get_ticker_series(data, ticker):
        """
        一括取得したデータから特定の銘柄のCloseとVolumeを抽出する
        """
        try:
            # yfinanceのデータ構造に対応
            if isinstance(data.columns, pd.MultiIndex):
                prices = data[ticker]['Close'].values
                volumes = data[ticker]['Volume'].values
            else:
                prices = data['Close'].values
                volumes = data['Volume'].values
            return prices, volumes
        except Exception as e:
            print(f"Error extracting data for {ticker}: {e}")
            return None, None

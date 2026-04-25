import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import sys

# srcディレクトリをパスに追加
sys.path.append(os.path.dirname(__file__))

from kalman_filter import VolumeWeightedKalman
from data_loader import DataLoader

st.set_page_config(page_title="Kinetic-Momentum-S Dashboard", layout="wide")

st.title("🚀 Kinetic-Momentum-S Dashboard")
st.markdown("物理学的モメンタム × カルマンフィルタによる高度運用管理")

# サイドバー設定
st.sidebar.header("Settings")
universe_input = st.sidebar.text_area("Universe (Tickers)", "7013.T, 7203.T, 8306.T, 9432.T, 6758.T, 8035.T, 9101.T")
tickers = [t.strip() for t in universe_input.split(",")]

# データ読み込み
@st.cache_data
def load_data(tickers):
    loader = DataLoader()
    data = loader.fetch_stock_data(tickers, period="2y")
    return data

data = load_data(tickers)

# メインコンテンツ
tab1, tab2, tab3 = st.tabs(["Portfolio Overview", "Stock Analysis", "Decision Log"])

with tab1:
    st.header("Portfolio Summary")
    # 簡易的なデモデータ（本来はS3や履歴ファイルから読み込む）
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Asset", "¥523,240", "+4.65%")
    col2.metric("Monthly Return", "+1.2%", "¥6,200")
    col3.metric("Cash Ratio", "15.2%", "-2.1%")
    col4.metric("Active Stocks", "8 / 10")

    # 資産推移グラフ（ダミー）
    dates = pd.date_range(start="2023-01-01", periods=12, freq="M")
    equity = [500000, 505000, 502000, 510000, 515000, 512000, 520000, 525000, 522000, 530000, 535000, 523240]
    fig_equity = px.line(x=dates, y=equity, title="Equity Curve (Historical)")
    st.plotly_chart(fig_equity, use_container_width=True)

with tab2:
    st.header("Individual Stock Analysis")
    selected_ticker = st.selectbox("Select Ticker", tickers)
    
    loader = DataLoader()
    prices, volumes = loader.get_ticker_series(data, selected_ticker)
    
    if prices is not None:
        # カルマンフィルタ適用
        kf = VolumeWeightedKalman(base_R=1.0, Q_var=0.1) # 最適化されたパラメータ
        res_df = kf.batch_process(prices, volumes)
        
        # チャート作成
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.index, y=prices, name="Actual Price", line=dict(color='black', width=1)))
        fig.add_trace(go.Scatter(x=data.index, y=res_df['position'], name="Kalman Position", line=dict(color='blue', width=2)))
        
        st.plotly_chart(fig, use_container_width=True)
        
        col_a, col_v = st.columns(2)
        with col_a:
            st.subheader("Velocity & Acceleration")
            fig_v = px.line(res_df, x=data.index, y=['velocity', 'acceleration'], title="Kinetic States")
            st.plotly_chart(fig_v, use_container_width=True)
        with col_v:
            st.subheader("Observation Noise (R)")
            fig_r = px.line(res_df, x=data.index, y='R', title="Dynamic R (Volume Weighted)")
            st.plotly_chart(fig_r, use_container_width=True)

with tab3:
    st.header("Decision Log")
    st.info("カルマンフィルタによる直近の意思決定ロジックを表示します。")
    
    log_data = []
    for t in tickers:
        p, v = loader.get_ticker_series(data, t)
        if p is not None:
            kf = VolumeWeightedKalman(base_R=1.0, Q_var=0.1)
            res = kf.batch_process(p, v).iloc[-1]
            status = "BUY/HOLD" if res['velocity'] > 0 else "CASH OUT"
            log_data.append({
                "Ticker": t,
                "Status": status,
                "Velocity": round(res['velocity'], 2),
                "Acceleration": round(res['acceleration'], 4),
                "Divergence": "Yes" if res['is_divergence'] else "No"
            })
    
    st.table(pd.DataFrame(log_data))

st.sidebar.markdown("---")
st.sidebar.write("Last Updated:", datetime.now().strftime("%Y-%m-%d %H:%M"))

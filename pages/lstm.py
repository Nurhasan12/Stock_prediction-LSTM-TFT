import streamlit as st
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
import pandas as pd
from utils.helper import load_assets, load_stock_data
from sklearn.metrics import mean_absolute_percentage_error

# --- HEADER HALAMAN ---
st.title("🧠 LSTM Model Forecasting")
ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])

# 1. Tampilkan Visualisasi Data Historis (Fitur Awal)
df = load_stock_data(ticker)
st.subheader(f"Data Historis: {ticker}")
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=df['date'], 
    y=df['close'], 
    name='Harga Close', 
    line=dict(color='#1f77b4')
))
st.plotly_chart(fig_hist, use_container_width=True)

# 2. Tombol Prediksi & Validasi
if st.button(f"Jalankan Validasi Prediksi untuk {ticker}"):
    try:
        # Load assets via helper
        model, s_x, s_y, conf = load_assets(ticker, "lstm")
        
        with st.spinner(f'Menghitung Validasi...'):
            # Ambil input: 30 hari SEBELUM 7 hari terakhir
            input_df = df.iloc[-(conf['window_size'] + conf['horizon']) : -conf['horizon']]
            
            # Ambil data aktual 7 hari terakhir untuk pembanding
            actual_last_7 = df.tail(conf['horizon'])
            
            # Preprocessing & Inference
            scaled_input = s_x.transform(input_df[conf['features']])
            input_3d = np.expand_dims(scaled_input, axis=0)
            
            # Pakai GPU kalau tersedia
            with tf.device('/GPU:0'):
                pred_sc = model.predict(input_3d, verbose=0)
            
            prediction = s_y.inverse_transform(pred_sc.reshape(-1, 1)).flatten()
            
        st.success(f"Validasi {ticker} Berhasil!")

        # 3. Visualisasi Perbandingan Head-to-Head (Fitur Utama)
        fig_val = go.Figure()

        # Plot Data Historis (Konteks)
        context_df = df.iloc[-50:-7] 
        fig_val.add_trace(go.Scatter(
            x=context_df['date'], y=context_df['close'], 
            name='Historical Context', line=dict(color='gray', width=1)
        ))

        # Plot Actual (7 Hari Terakhir) - GARIS HIJAU
        fig_val.add_trace(go.Scatter(
            x=actual_last_7['date'], y=actual_last_7['close'], 
            name='Actual (Ground Truth)', line=dict(color='green', width=3)
        ))

        # Plot Prediction (7 Hari Terakhir) - GARIS MERAH PUTUS-PUTUS
        fig_val.add_trace(go.Scatter(
            x=actual_last_7['date'], y=prediction, 
            name='LSTM Prediction', line=dict(color='red', dash='dash', width=3)
        ))

        fig_val.update_layout(
            title=f"Perbandingan Prediksi vs Aktual - {ticker}", 
            hovermode="x unified"
        )
        st.plotly_chart(fig_val, use_container_width=True)

        # 4. Metrik MAPE
        mape_val = mean_absolute_percentage_error(actual_last_7['close'], prediction) * 100
        st.metric("MAPE pada 7 Hari Terakhir", f"{mape_val:.2f}%")
        
        # 5. Tabel Perbandingan Detail (Fitur Tabel)
        st.subheader("Detail Perbandingan Harga")
        comparison_df = pd.DataFrame({
            "Tanggal": actual_last_7['date'].dt.date,
            "Harga Aktual": actual_last_7['close'].values,
            "Harga Prediksi": prediction.round(2),
            "Selisih (IDR)": (actual_last_7['close'].values - prediction).round(2)
        })
        st.dataframe(comparison_df, use_container_width=True)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat loading model/data: {e}")

# --- FOOTER ---
st.divider()
st.caption("LSTM Module - Research Development")
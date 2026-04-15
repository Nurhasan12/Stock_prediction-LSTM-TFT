import streamlit as st
import tensorflow as tf
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Stock Analysis - LSTM vs TFT", layout="wide")

# --- FUNGSI HELPER (Caching agar M4 tidak kerja dua kali) ---
@st.cache_resource
def load_assets(ticker, model_type="lstm"):
    """Load model, scaler, dan config berdasarkan ticker dan jenis model"""
    base_path = f"artifacts/{model_type}/{ticker}"
    
    # Load Model (Handle format .keras)
    model_path = os.path.join(base_path, f"{ticker}_best.keras")
    model = tf.keras.models.load_model(model_path)
    
    # Load Scalers & Config
    scaler_x = joblib.load(os.path.join(base_path, "scaler_X.joblib"))
    scaler_y = joblib.load(os.path.join(base_path, "scaler_y.joblib"))
    config = joblib.load(os.path.join(base_path, "config.joblib"))
    
    return model, scaler_x, scaler_y, config

def load_stock_data(ticker):
    """Load data CSV lokal"""
    df = pd.read_csv(f"data/{ticker}.csv")
    df['date'] = pd.to_datetime(df['date'])
    return df

# --- SIDEBAR MENU ---
with st.sidebar:
    st.title("📌 Dashboard TA")
    menu = st.radio("Pilih Menu:", ["LSTM Analysis", "TFT Analysis", "Bandingkan (Diebold-Mariano)"])
    st.divider()
    st.caption("User: Nurhasan\nDevice: MacBook Pro M4")

# ==========================================
# HALAMAN 1: LSTM ANALYSIS
# ==========================================
if menu == "LSTM Analysis":
    st.title("🧠 LSTM Model Forecasting")
    ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])
    
    # 1. Tampilkan Visualisasi Data Historis
    df = load_stock_data(ticker)
    st.subheader(f"Data Historis: {ticker}")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=df['date'], y=df['close'], name='Harga Close', line=dict(color='#1f77b4')))
    st.plotly_chart(fig_hist, use_container_width=True)

    # 2. Tombol Prediksi
    if st.button(f"Jalankan Validasi Prediksi untuk {ticker}"):
        try:
            model, s_x, s_y, conf = load_assets(ticker, "lstm")
            
            with st.spinner(f'Menghitung Validasi...'):
                # 1. Ambil input: 30 hari SEBELUM 7 hari terakhir
                # (Data penutup untuk input adalah baris ke -37 sampai -8)
                input_df = df.iloc[-(conf['window_size'] + conf['horizon']) : -conf['horizon']]
                
                # 2. Ambil data aktual 7 hari terakhir untuk pembanding
                actual_last_7 = df.tail(conf['horizon'])
                
                # 3. Preprocessing & Inference
                scaled_input = s_x.transform(input_df[conf['features']])
                input_3d = np.expand_dims(scaled_input, axis=0)
                
                with tf.device('/GPU:0'):
                    pred_sc = model.predict(input_3d, verbose=0)
                
                prediction = s_y.inverse_transform(pred_sc.reshape(-1, 1)).flatten()
                
            st.success(f"Validasi {ticker} Berhasil!")

            # 4. Visualisasi Perbandingan Head-to-Head
            fig_val = go.Figure()

            # Plot Data Historis (Konteks)
            context_df = df.iloc[-50:-7] # 50 hari sebelum 7 hari terakhir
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

            fig_val.update_layout(title=f"Perbandingan Prediksi vs Aktual - {ticker}", hovermode="x unified")
            st.plotly_chart(fig_val, use_container_width=True)

            # 5. Tabel Metrik Instan (Opsional tapi keren)
            from sklearn.metrics import mean_absolute_percentage_error
            mape_val = mean_absolute_percentage_error(actual_last_7['close'], prediction) * 100
            
            st.metric("MAPE pada 7 Hari Terakhir", f"{mape_val:.2f}%")
            
            # Tampilkan Tabel Perbandingan
            comparison_df = pd.DataFrame({
                "Tanggal": actual_last_7['date'].dt.date,
                "Harga Aktual": actual_last_7['close'].values,
                "Harga Prediksi": prediction.round(2),
                "Selisih (IDR)": (actual_last_7['close'].values - prediction).round(2)
            })
            st.dataframe(comparison_df, use_container_width=True)

        except Exception as e:
            st.error(f"Error: {e}")

# ==========================================
# HALAMAN 2: TFT ANALYSIS
# ==========================================
elif menu == "TFT Analysis":
    st.title("🔋 TFT Model Analysis")
    st.info("Keterangan: TFT (Temporal Fusion Transformer) menggunakan mekanisme Attention untuk memproses data time-series.")
    
    ticker = st.selectbox("Pilih Saham (TFT):", ["ADRO", "BBRI", "TLKM"])
    df = load_stock_data(ticker)
    
    st.subheader(f"Eksplorasi Dataset: {ticker}")
    st.dataframe(df.tail(10), use_container_width=True)
    
    if st.button(f"Jalankan Prediksi TFT untuk {ticker}"):
        st.warning("Model TFT dalam folder 'artifacts/tft' belum terdeteksi. Pastikan model sudah di-download.")
        # Nanti tambahkan logika load_assets(ticker, "tft") di sini

# ==========================================
# HALAMAN 3: BANDINGKAN (DIEBOLD-MARIANO)
# ==========================================
elif menu == "Bandingkan (Diebold-Mariano)":
    st.title("⚖️ Perbandingan Model (Diebold-Mariano)")
    st.markdown("""
    Halaman ini membandingkan performa model **LSTM** dan **TFT** menggunakan uji statistik **Diebold-Mariano**.
    """)
    
    ticker = st.selectbox("Pilih Saham untuk Perbandingan:", ["ADRO", "BBRI", "TLKM"])
    
    st.divider()
    
    # Placeholder Hasil Uji Statistik
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("DM Statistic", "-2.45")
    with col2:
        st.metric("P-Value", "0.014")
    with col3:
        st.metric("Signifikansi", "0.05")

    st.info("💡 Interpretasi: Jika P-Value < 0.05, maka terdapat perbedaan signifikan secara statistik antara kedua model.")
    
    # Perbandingan Visual (Placeholder)
    st.subheader("Visualisasi Head-to-Head")
    st.caption("Grafik ini akan menampilkan perbandingan error residu antara LSTM dan TFT.")

# --- FOOTER ---
st.divider()
st.caption("Fakultas Teknologi Industri - Teknik Informatika Unissula")
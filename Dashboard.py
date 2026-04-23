"""
app.py — Main Streamlit App Entry Point
Stock Forecast: LSTM vs TFT
"""

import streamlit as st

st.set_page_config(
    page_title='Stock Forecast Dashboard',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.title('Stock Forecast')
#     st.caption('BBRI · TLKM · ADRO')
#     st.divider()
#     st.caption('Deep Learning · PyTorch Forecasting')

# ── Home Page ─────────────────────────────────────────────────────────────────
st.title("Stock Forecast Dashboard")
st.caption("Prediksi Harga Saham dengan Deep Learning — LSTM vs Temporal Fusion Transformer")
st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("LSTM Model")
    st.caption("Long Short-Term Memory")
    st.info(
        "Model **baseline** yang andal untuk memprediksi data time series "
        "dengan mempelajari pola jangka panjang dan pendek dari data historis."
    )

with col2:
    st.subheader("TFT Model")
    st.caption("Temporal Fusion Transformer")
    st.info(
        "Model **state-of-the-art** yang dirancang khusus untuk multi-horizon "
        "time series dengan mekanisme attention dan interpretabilitas tingkat tinggi."
    )

st.divider()
st.subheader("Detail Proyek")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.metric(label="Emiten Saham", value="3 Saham", delta="BBRI · TLKM · ADRO")

with col_b:
    st.metric(label="Horizon Prediksi", value="7 Hari", delta="H1 – H7")

with col_c:
    st.metric(label="Pendekatan", value="Deep Learning", delta="PyTorch Forecasting")

st.divider()
st.info("💡 **Tips:** Gunakan navigasi di sidebar untuk mengeksplorasi prediksi dari masing-masing model serta membandingkan performanya.")
st.caption("LSTM Module · TFT Module · Comparison (DM Test)")

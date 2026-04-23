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

# ── Sidebar Navigation ────────────────────────────────────────────────────
with st.sidebar:
    st.title('📊 Stock Forecast')
    st.caption('BBRI · TLKM · ADRO')
    st.divider()
    st.caption('PyTorch Forecasting')

# ── Home Page Content ─────────────────────────────────────────────────────
st.markdown("""
    <div style="text-align: center; padding: 2rem 0;">
        <h1 style="font-weight: 800; font-size: 3rem; margin-bottom: 0;">📈 Stock Forecast</h1>
        <p style="font-size: 1.2rem; color: #666; margin-top: 0.5rem;">Deep Learning untuk Prediksi Harga Saham Masa Depan</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
        <div style="background-color: #1e1e1e; padding: 1.5rem; border-radius: 10px; height: 100%; border-left: 5px solid #4CAF50; color: white;">
            <h3 style="margin-top: 0; color: white;">🤖 LSTM Model</h3>
            <p><strong>Long Short-Term Memory</strong></p>
            <p style="color: #ccc;">Model <i>baseline</i> yang andal untuk memprediksi data time series dengan mempelajari pola jangka panjang dan pendek dari data historis.</p>
        </div>
    """, unsafe_allow_html=True)
    
with col2:
    st.markdown("""
        <div style="background-color: #1e1e1e; padding: 1.5rem; border-radius: 10px; height: 100%; border-left: 5px solid #2196F3; color: white;">
            <h3 style="margin-top: 0; color: white;">🧠 TFT Model</h3>
            <p><strong>Temporal Fusion Transformer</strong></p>
            <p style="color: #ccc;">Model <i>state-of-the-art</i> yang dirancang khusus untuk multi-horizon time series dengan mengombinasikan mekanisme attention dan interpretabilitas tingkat tinggi.</p>
        </div>
    """, unsafe_allow_html=True)
    
st.markdown("<br>", unsafe_allow_html=True)

st.markdown("### 🎯 Detail Proyek")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.info("**🏢 Emiten Saham**\n\nBBRI, TLKM, ADRO")
    
with col_b:
    st.success("**⏱️ Horizon Prediksi**\n\n7 Hari ke Depan")
    
with col_c:
    st.warning("**🛠️ Pendekatan**\n\nDeep Learning (PyTorch)")
    
st.markdown("---")
st.info("💡 **Tips:** Gunakan navigasi di sidebar untuk mengeksplorasi prediksi dari masing-masing model serta membandingkan performanya.")

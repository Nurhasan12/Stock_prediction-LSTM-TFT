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

    page = st.radio(
        'Pilih Model',
        ['🏠 Home', '🤖 LSTM', '🧠 TFT', '⚖️ Comparison'],
        label_visibility='collapsed',
    )
    st.divider()
    st.caption('Mac Air M4 | PyTorch Forecasting')

# ── Page routing ──────────────────────────────────────────────────────────
if page == '🏠 Home':
    st.title('📊 Stock Price Forecasting Dashboard')
    st.markdown("""
    Selamat datang di **Stock Forecast Dashboard**.

    Dashboard ini membandingkan dua model deep learning untuk prediksi harga saham:

    | Model | Deskripsi |
    |-------|-----------|
    | 🤖 **LSTM** | Long Short-Term Memory — baseline model |
    | 🧠 **TFT**  | Temporal Fusion Transformer — state-of-the-art |

    **Saham yang diprediksi:** BBRI · TLKM · ADRO

    **Horizon prediksi:** 7 hari ke depan

    ---
    Gunakan menu di sidebar untuk melihat hasil masing-masing model.
    """)

elif page == '🤖 LSTM':
    try:
        from pages import lstm
        lstm.render()
    except Exception as e:
        st.error(f'Halaman LSTM error: {e}')

elif page == '🧠 TFT':
    try:
        from pages import tft
        tft.render()
    except Exception as e:
        st.error(f'Halaman TFT error: {e}')
        import traceback
        st.code(traceback.format_exc())

elif page == '⚖️ Comparison':
    try:
        from pages import comparison
        comparison.render()
    except Exception as e:
        st.error(f'Halaman Comparison error: {e}')

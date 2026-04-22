import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

st.title("📊 TFT Model Forecasting")

ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])

BASE_DIR     = Path(__file__).parent
ARTIFACT_DIR = (BASE_DIR.parent / "artifacts" / "tft").resolve()

# ── LOAD DATA ─────────────────────────────────────────────
@st.cache_data
def load_eval():
    return pd.read_csv(ARTIFACT_DIR / 'last_window_evaluation.csv', parse_dates=['date'])

@st.cache_data
def load_raw():
    raw = pd.read_parquet(ARTIFACT_DIR / "raw_data.parquet")
    raw['date'] = pd.to_datetime(raw['date'])
    return raw

eval_df = load_eval()
raw_data = load_raw()

# ── HISTORICAL DATA ───────────────────────────────────────
df = raw_data[raw_data['ticker'] == ticker].sort_values('date')

st.subheader(f"Data Historis: {ticker}")
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=df['date'],
    y=df['close'],
    name='Harga Close',
    line=dict(color='#1f77b4')
))
st.plotly_chart(fig_hist, use_container_width=True)

# ── BUTTON ────────────────────────────────────────────────
if st.button(f"Jalankan Validasi TFT untuk {ticker}"):
    try:
        ticker_df = eval_df[eval_df['ticker'] == ticker].copy()

        if ticker_df.empty:
            st.error(f"Data evaluasi untuk {ticker} tidak ditemukan.")
        else:
            st.success(f"Validasi {ticker} Berhasil!")

            # ── VISUALISASI ───────────────────────────────
            fig = go.Figure()

            context_df = df.iloc[-50:-7]
            fig.add_trace(go.Scatter(
                x=context_df['date'],
                y=context_df['close'],
                name='Historical Context',
                line=dict(color='gray', width=1)
            ))
            fig.add_trace(go.Scatter(
                x=ticker_df['date'],
                y=ticker_df['actual'],
                name='Actual (Ground Truth)',
                line=dict(color='green', width=3)
            ))
            fig.add_trace(go.Scatter(
                x=ticker_df['date'],
                y=ticker_df['predicted'],
                name='TFT Prediction',
                line=dict(color='orange', dash='dash', width=3)
            ))

            fig.update_layout(
                title=f"Perbandingan Prediksi vs Aktual - {ticker}",
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── MAPE ──────────────────────────────────────
            mape_val = ticker_df['mape'].mean()
            st.metric("MAPE pada 7 Hari Terakhir", f"{mape_val:.2f}%")

            # ── TABLE ─────────────────────────────────────
            st.subheader("Detail Perbandingan Harga")
            comp_df = pd.DataFrame({
                "Tanggal": ticker_df['date'].dt.date.values,
                "Harga Aktual": ticker_df['actual'].values,
                "Harga Prediksi": ticker_df['predicted'].round(2).values,
                "Selisih (IDR)": ticker_df['error'].round(2).values,
                "MAPE (%)": ticker_df['mape'].round(2).values,
            })
            st.dataframe(comp_df, use_container_width=True)

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

# ── FOOTER ────────────────────────────────────────────────
st.divider()
st.caption("TFT Module - Research Development")
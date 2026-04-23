import streamlit as st
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
from utils.helper import load_assets, load_stock_data
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error

BASE_DIR     = Path(__file__).parent
ARTIFACT_DIR = (BASE_DIR.parent / "artifacts" / "lstm").resolve()

# --- HEADER ---
st.title("LSTM Model Forecasting")
ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])

# ── LOAD SAVED PREDICTIONS (untuk metrik test set) ─────────
@st.cache_data
def load_lstm_predictions():
    return pd.read_csv(ARTIFACT_DIR / "lstm_predictions.csv", parse_dates=['date'])

lstm_preds = load_lstm_predictions()

# ── DATA HISTORIS ──────────────────────────────────────────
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

# ── TOMBOL VALIDASI ────────────────────────────────────────
if st.button(f"Jalankan Validasi Prediksi untuk {ticker}"):
    try:
        model, s_x, s_y, conf = load_assets(ticker, "lstm")

        with st.spinner("Menghitung validasi..."):
            input_df      = df.iloc[-(conf['window_size'] + conf['horizon']): -conf['horizon']]
            actual_last_7 = df.tail(conf['horizon'])

            scaled_input = s_x.transform(input_df[conf['features']])
            input_3d     = np.expand_dims(scaled_input, axis=0)

            with tf.device('/GPU:0'):
                pred_sc = model.predict(input_3d, verbose=0)

            prediction = s_y.inverse_transform(pred_sc.reshape(-1, 1)).flatten()

        st.success(f"Validasi {ticker} Berhasil!")

        # ── VISUALISASI ────────────────────────────────────
        fig_val = go.Figure()
        fig_val.add_trace(go.Scatter(
            x=df.tail(60)['date'], y=df.tail(60)['close'],
            name='Actual', line=dict(color='#1f77b4', width=1.8)
        ))
        fig_val.add_trace(go.Scatter(
            x=actual_last_7['date'], y=prediction,
            name='LSTM Prediction', line=dict(color='red', dash='dash', width=2.5)
        ))
        fig_val.update_layout(
            title=f"Perbandingan Prediksi vs Aktual - {ticker}",
            hovermode="x unified"
        )
        st.plotly_chart(fig_val, use_container_width=True)

        # ── METRIK EVALUASI ────────────────────────────────
        st.subheader("Metrik Evaluasi")

        tab_lw, tab_horizon = st.tabs([ #tab_full
            "7 Hari Terakhir",
            # "Test Set (Overall)",
            "Per Horizon"
        ])

        # hitung metrik 7 hari terakhir dari prediksi live
        actual_vals = actual_last_7['close'].values
        mae_lw  = mean_absolute_error(actual_vals, prediction)
        rmse_lw = np.sqrt(np.mean((actual_vals - prediction) ** 2))
        mape_lw = mean_absolute_percentage_error(actual_vals, prediction) * 100

        with tab_lw:
            st.caption("Evaluasi pada 7 hari terakhir (periode validasi akhir).")

            c1, c2, c3 = st.columns(3)
            c1.metric("MAE (IDR)",  f"{mae_lw:.2f}")
            c2.metric("RMSE (IDR)", f"{rmse_lw:.2f}")
            c3.metric("MAPE (%)",   f"{mape_lw:.4f}")

            st.subheader("Detail Perbandingan Harga")
            comparison_df = pd.DataFrame({
                "Tanggal":        actual_last_7['date'].dt.date.values,
                "Harga Aktual":   actual_vals,
                "Harga Prediksi": prediction.round(2),
                "Selisih (IDR)":  (actual_vals - prediction).round(2),
                "MAPE (%)":       (np.abs((actual_vals - prediction) / actual_vals) * 100).round(4),
            })
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        # with tab_full:
        #     st.caption("Evaluasi pada keseluruhan test set (7 prediksi per ticker dari lstm_predictions.csv).")

        #     ticker_pred = lstm_preds[lstm_preds['ticker'] == ticker].copy()
        #     if not ticker_pred.empty:
        #         a  = ticker_pred['actual'].values
        #         p  = ticker_pred['predicted'].values
        #         mae_f  = mean_absolute_error(a, p)
        #         rmse_f = np.sqrt(np.mean((a - p) ** 2))
        #         mape_f = mean_absolute_percentage_error(a, p) * 100

        #         c1, c2, c3 = st.columns(3)
        #         c1.metric("MAE (IDR)",  f"{mae_f:.2f}")
        #         c2.metric("RMSE (IDR)", f"{rmse_f:.2f}")
        #         c3.metric("MAPE (%)",   f"{mape_f:.4f}")

        #     st.subheader("Semua Saham — Test Set")
        #     rows = []
        #     for t in ["ADRO", "BBRI", "TLKM"]:
        #         tp = lstm_preds[lstm_preds['ticker'] == t]
        #         if tp.empty:
        #             continue
        #         a = tp['actual'].values
        #         p = tp['predicted'].values
        #         rows.append({
        #             "Ticker":    t,
        #             "MAE (IDR)": round(mean_absolute_error(a, p), 2),
        #             "RMSE (IDR)": round(float(np.sqrt(np.mean((a - p) ** 2))), 2),
        #             "MAPE (%)":  round(mean_absolute_percentage_error(a, p) * 100, 4),
        #         })
        #     st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with tab_horizon:
            st.caption(f"Performa model per step prediksi H1-H7 untuk {ticker}.")

            ticker_pred = lstm_preds[lstm_preds['ticker'] == ticker].copy()
            if not ticker_pred.empty and 'horizon' in ticker_pred.columns:
                ticker_pred = ticker_pred.sort_values('horizon')
                h_rows = []
                for _, row in ticker_pred.iterrows():
                    err = abs(row['actual'] - row['predicted'])
                    mpe = err / row['actual'] * 100
                    h_rows.append({
                        "Horizon": f"H{int(row['horizon'])}",
                        "MAE (IDR)":  round(err, 2),
                        "MAPE (%)":   round(mpe, 4),
                    })
                h_df = pd.DataFrame(h_rows)

                fig_h = go.Figure()
                fig_h.add_trace(go.Scatter(
                    x=h_df['Horizon'], y=h_df['MAE (IDR)'],
                    name='MAE', mode='lines+markers',
                    line=dict(color='#1f77b4', width=2), marker=dict(size=7)
                ))
                fig_h.add_trace(go.Scatter(
                    x=h_df['Horizon'], y=h_df['MAPE (%)'],
                    name='MAPE (%)', mode='lines+markers',
                    yaxis='y2',
                    line=dict(color='#2ca02c', width=2, dash='dot'), marker=dict(size=7)
                ))
                fig_h.update_layout(
                    title=f"Error per Horizon - {ticker}",
                    xaxis=dict(title="Horizon"),
                    yaxis=dict(title="MAE (IDR)", side='left'),
                    yaxis2=dict(title="MAPE (%)", overlaying='y', side='right', showgrid=False),
                    hovermode='x unified',
                    legend=dict(orientation='h', y=1.1),
                    height=350,
                )
                st.plotly_chart(fig_h, use_container_width=True)
                st.dataframe(h_df, use_container_width=True, hide_index=True)
            else:
                st.info("Data per-horizon tidak tersedia.")

    except Exception as e:
        st.error(f"Terjadi kesalahan saat loading model/data: {e}")

# --- FOOTER ---
st.divider()
st.caption("LSTM Module - Research Development")
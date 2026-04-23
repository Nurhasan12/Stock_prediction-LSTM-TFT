import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import pickle
import json
from pathlib import Path 

BASE_DIR     = Path(__file__).parent
ARTIFACT_DIR = (BASE_DIR.parent / "artifacts" / "tft").resolve()

st.title("TFT Model Forecasting")

ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])

# ── LOAD DATA ─────────────────────────────────────────────
@st.cache_data
def load_eval():
    return pd.read_csv(ARTIFACT_DIR / 'last_window_evaluation.csv', parse_dates=['date'])

@st.cache_data
def load_raw():
    raw = pd.read_parquet(ARTIFACT_DIR / "raw_data.parquet")
    raw['date'] = pd.to_datetime(raw['date'])
    return raw

@st.cache_data
def load_eval_metrics():
    return pd.read_csv(ARTIFACT_DIR / "evaluation_metrics.csv")

@st.cache_data
def load_vsn():
    with open(ARTIFACT_DIR / "vsn_importance.pkl", "rb") as f:
        return pickle.load(f)

eval_df      = load_eval()
raw_data     = load_raw()
eval_metrics = load_eval_metrics()
vsn_data     = load_vsn()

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
if st.button(f"Prediksi {ticker} "):
    try:
        ticker_df = eval_df[eval_df['ticker'] == ticker].copy()

        if ticker_df.empty:
            st.error(f"Data evaluasi untuk {ticker} tidak ditemukan.")
        else:
            with st.spinner("Memuat hasil validasi..."):
                import time
                time.sleep(1.2)

            st.success(f"Prediksi {ticker} Berhasil!")

            # ── VISUALISASI 
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df.tail(60)['date'], y=df.tail(60)['close'],
                name='Actual', line=dict(color='#1f77b4', width=1.8)
            ))
            fig.add_trace(go.Scatter(
                x=ticker_df['date'], y=ticker_df['predicted'],
                name='TFT Prediction', line=dict(color='orange', dash='dash', width=2.5)
            ))
            fig.update_layout(
                title=f"Perbandingan Prediksi vs Aktual - {ticker}",
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── METRIK EVALUASI ────────────────────────────
            st.subheader("Metrik Evaluasi")

            tab_lw, tab_horizon = st.tabs([ # tab_full
                "Overall",
                # "Test Set (Overall)",
                "Per Horizon"
            ])

            with tab_lw:
                st.caption("Evaluasi pada prediksi 7 hari")
                row = ticker_df.copy()
                mae_lw  = (ticker_df['actual'] - ticker_df['predicted']).abs().mean()
                rmse_lw = ((ticker_df['actual'] - ticker_df['predicted']) ** 2).mean() ** 0.5
                mape_lw = ticker_df['mape'].mean()

                c1, c2, c3 = st.columns(3)
                c1.metric("MAE (IDR)",  f"{mae_lw:.2f}")
                c2.metric("RMSE (IDR)", f"{rmse_lw:.2f}")
                c3.metric("MAPE (%)",   f"{mape_lw:.4f}")

                st.subheader("Detail Perbandingan Harga")
                comp_df = pd.DataFrame({
                    "Tanggal":        ticker_df['date'].dt.date.values,
                    "Harga Aktual":   ticker_df['actual'].values,
                    "Harga Prediksi": ticker_df['predicted'].round(2).values,
                    "Selisih (IDR)":  ticker_df['error'].round(2).values,
                    "MAPE (%)":       ticker_df['mape'].round(2).values,
                })
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # with tab_full:
            #     st.caption("Evaluasi pada keseluruhan test set (rata-rata semua horizon H1-H7).")
            #     overall = eval_metrics[
            #         (eval_metrics['ticker'] == ticker) &
            #         (eval_metrics['horizon'] == 'overall')
            #     ]
            #     if not overall.empty:
            #         r = overall.iloc[0]
            #         c1, c2, c3 = st.columns(3)
            #         c1.metric("MAE (IDR)",  f"{r['MAE']:.2f}")
            #         c2.metric("RMSE (IDR)", f"{r['RMSE']:.2f}")
            #         c3.metric("MAPE (%)",   f"{r['MAPE']:.4f}")

            #     st.subheader("Semua Saham — Test Set")
            #     df_overall = eval_metrics[
            #         eval_metrics['horizon'] == 'overall'
            #     ][['ticker', 'MAE', 'RMSE', 'MAPE']].reset_index(drop=True)
            #     st.dataframe(df_overall, use_container_width=True, hide_index=True)

            with tab_horizon:
                st.caption(f"Performa model per step prediksi H1-H7 untuk {ticker}.")
                horizons = eval_metrics[
                    (eval_metrics['ticker'] == ticker) &
                    (eval_metrics['horizon'] != 'overall')
                ].copy()

                if not horizons.empty:
                    fig_h = go.Figure()
                    fig_h.add_trace(go.Scatter(
                        x=horizons['horizon'], y=horizons['MAE'],
                        name='MAE', mode='lines+markers',
                        line=dict(color='#1f77b4', width=2), marker=dict(size=7)
                    ))
                    fig_h.add_trace(go.Scatter(
                        x=horizons['horizon'], y=horizons['RMSE'],
                        name='RMSE', mode='lines+markers',
                        line=dict(color='#ff7f0e', width=2), marker=dict(size=7)
                    ))
                    fig_h.add_trace(go.Scatter(
                        x=horizons['horizon'], y=horizons['MAPE'],
                        name='MAPE (%)', mode='lines+markers',
                        yaxis='y2',
                        line=dict(color='#2ca02c', width=2, dash='dot'), marker=dict(size=7)
                    ))
                    fig_h.update_layout(
                        title=f"Error per Horizon - {ticker}",
                        xaxis=dict(title="Horizon"),
                        yaxis=dict(title="Error (IDR)", side='left'),
                        yaxis2=dict(title="MAPE (%)", overlaying='y', side='right', showgrid=False),
                        hovermode='x unified',
                        legend=dict(orientation='h', y=1.1),
                        height=380,
                    )
                    st.plotly_chart(fig_h, use_container_width=True)
                    st.dataframe(
                        horizons[['horizon', 'MAE', 'RMSE', 'MAPE']].rename(columns={'horizon': 'Horizon'}),
                        use_container_width=True, hide_index=True
                    )

            st.divider()

            # ── VSN — VARIABLE IMPORTANCE ──────────────────
            st.subheader("Variable Selection Network (VSN) — Kepentingan Variabel")
            st.caption(
                "VSN adalah komponen TFT yang secara otomatis membobot kontribusi setiap variabel input. "
                "Nilai yang lebih besar berarti variabel tersebut lebih berpengaruh terhadap prediksi."
            )

            def plot_vsn_bar(importance_dict: dict, title: str, color: str, key: str):
                items  = sorted(importance_dict.items(), key=lambda x: x[1])
                labels = [k for k, _ in items]
                values = [v for _, v in items]
                total  = sum(values)
                pct    = [v / total * 100 for v in values]

                fig = go.Figure(go.Bar(
                    x=pct, y=labels,
                    orientation='h',
                    marker=dict(
                        color=pct,
                        colorscale=[[0, '#1a3a1a'], [0.5, color], [1.0, '#a3ffb0']],
                        showscale=False,
                    ),
                    text=[f"{p:.1f}%" for p in pct],
                    textposition='outside',
                    hovertemplate='<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>',
                ))
                fig.update_layout(
                    title=dict(text=title, font=dict(size=14)),
                    xaxis=dict(title="Kontribusi Relatif (%)", ticksuffix="%"),
                    yaxis=dict(tickfont=dict(size=11)),
                    height=max(300, len(labels) * 32 + 80),
                    margin=dict(l=10, r=80, t=50, b=40),
                    hovermode='y unified',
                )
                st.plotly_chart(fig, use_container_width=True, key=key)

                df_vsn = pd.DataFrame({
                    "Variabel":         labels[::-1],
                    "Score Raw":        [round(importance_dict[l], 2) for l in labels[::-1]],
                    "Kontribusi (%)":   [round(p, 2) for p in pct[::-1]],
                })
                st.dataframe(df_vsn, use_container_width=True, hide_index=True)

            vsn_tab_enc, vsn_tab_dec, vsn_tab_static = st.tabs([
                "Encoder (Past)", "Decoder (Future)", "Static"
            ])

            with vsn_tab_enc:
                st.caption("Variabel historis (time series masa lalu) yang diperhatikan encoder TFT.")
                plot_vsn_bar(vsn_data['encoder'], "VSN Encoder — Past Variables", '#2196F3', 'vsn_enc')

            with vsn_tab_dec:
                st.caption("Variabel future known (kalender/waktu) yang digunakan decoder.")
                plot_vsn_bar(vsn_data['decoder'], "VSN Decoder — Future Known Variables", '#FF9800', 'vsn_dec')

            with vsn_tab_static:
                st.caption("Variabel statis yang digunakan TFT untuk mengkondisikan konteks per saham.")
                plot_vsn_bar(vsn_data['static'], "VSN Static — Static Covariates", '#9C27B0', 'vsn_static')

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

# ── FOOTER ────────────────────────────────────────────────
st.divider()
st.caption("TFT Module - Research Development")
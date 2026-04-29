import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import json
import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from pathlib import Path
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer

BASE_DIR     = Path(__file__).parent
ARTIFACT_DIR = (BASE_DIR.parent / "artifacts" / "tft").resolve()
CKPT_DIR     = ARTIFACT_DIR / "checkpoints"

ALLOWED_TICKERS = {"ADRO", "BBRI", "TLKM"}

# --- HEADER ---
st.title("TFT Model Forecasting")

# ── LOAD CONFIG ────────────────────────────────────────────
@st.cache_data
def load_config() -> dict:
    with open(ARTIFACT_DIR / "config.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_eval_metrics():
    return pd.read_csv(ARTIFACT_DIR / "evaluation_metrics.csv")

@st.cache_data
def load_vsn():
    with open(ARTIFACT_DIR / "vsn_importance.pkl", "rb") as f:
        return pickle.load(f)
    
@st.cache_data
def load_scalers():
    import joblib
    return joblib.load(ARTIFACT_DIR / 'scalers.pkl')

@st.cache_data  
def load_scale_cols():
    import joblib
    return joblib.load(ARTIFACT_DIR / 'scale_cols.pkl')

scalers    = load_scalers()
scale_cols = load_scale_cols()

@st.cache_resource
def load_tft_model() -> TemporalFusionTransformer:
    ckpt_files = sorted(CKPT_DIR.glob("*.ckpt"))
    if not ckpt_files:
        raise FileNotFoundError(f"Tidak ada file .ckpt di: {CKPT_DIR}")
    
    best_ckpt = max(ckpt_files, key=lambda f: f.stat().st_mtime)
    st.caption(f"🔖 Model: `{best_ckpt.name}`")

    # patch torch.load supaya pakai weights_only=False
    import functools
    original_load = torch.load
    torch.load = functools.partial(original_load, weights_only=False)
    
    try:
        model = TemporalFusionTransformer.load_from_checkpoint(
            str(best_ckpt),
            map_location='cpu'
        )
    finally:
        torch.load = original_load  # kembalikan ke semula
    
    model = model.to(torch.device('mps'))
    model.eval()
    return model


def build_prediction_dataset(model: TemporalFusionTransformer, predict_df: pd.DataFrame) -> TimeSeriesDataSet:
    """Bangun dataset inferensi dari parameter dataset saat training agar skema fitur identik."""
    params = getattr(model, "dataset_parameters", None)
    if params is not None:
        return TimeSeriesDataSet.from_parameters(
            params,
            predict_df,
            predict=True,
            stop_randomization=True,
        )

    # Fallback jika checkpoint lama tidak menyimpan dataset_parameters.
    return TimeSeriesDataSet(
        predict_df,
        time_idx="time_idx",
        target=TARGET,
        group_ids=STATIC_CATS,
        max_encoder_length=MAX_ENCODER,
        max_prediction_length=HORIZON,
        time_varying_known_reals=KNOWN_R,
        time_varying_unknown_reals=UNKNOWN_R,
        static_categoricals=STATIC_CATS,
        target_normalizer=EncoderNormalizer(),
    )


def extract_point_prediction(raw_preds: dict, model: TemporalFusionTransformer, horizon: int) -> np.ndarray:
    """Ubah output TFT menjadi point forecast 1D sepanjang horizon."""
    pred_tensor = raw_preds["prediction"]

    # Untuk model dengan QuantileLoss, ambil point prediction (median/ekspektasi) dari loss object.
    try:
        pred_tensor = model.loss.to_prediction(pred_tensor)
    except Exception:
        pass

    pred_np = np.asarray(pred_tensor.detach().cpu().numpy())

    # Normalisasi dimensi output umum TFT: [batch, horizon, q] atau [batch, horizon].
    if pred_np.ndim == 3:
        pred_np = pred_np[:, :, pred_np.shape[-1] // 2]

    if pred_np.ndim == 2:
        pred_vec = pred_np[0]
    elif pred_np.ndim == 1:
        pred_vec = pred_np
    else:
        pred_vec = pred_np.reshape(-1)

    pred_vec = np.asarray(pred_vec, dtype=float).reshape(-1)

    if pred_vec.size != horizon:
        raise ValueError(
            f"Panjang prediksi ({pred_vec.size}) tidak sesuai horizon ({horizon})."
        )

    return pred_vec


def inverse_scale_target(pred_scaled: np.ndarray, ticker: str, target_col: str) -> np.ndarray:
    """Kembalikan prediksi target dari skala normalisasi ke skala asli (IDR)."""
    pred_scaled = np.asarray(pred_scaled, dtype=float).reshape(-1)

    if target_col not in scale_cols:
        return pred_scaled

    scaler = scalers.get(ticker)
    if scaler is None:
        return pred_scaled

    target_idx = scale_cols.index(target_col)

    # Mayoritas scaler training dipasang pada banyak fitur sekaligus.
    n_features = len(scale_cols)
    template = np.zeros((pred_scaled.shape[0], n_features), dtype=float)
    template[:, target_idx] = pred_scaled

    try:
        inv_full = scaler.inverse_transform(template)
        return inv_full[:, target_idx]
    except Exception:
        # Fallback jika scaler hanya mendukung 1 kolom.
        try:
            return scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
        except Exception:
            return pred_scaled

conf         = load_config()
eval_metrics = load_eval_metrics()
vsn_data     = load_vsn()

# shortcut dari config
MAX_ENCODER = conf["MAX_ENCODER_LENGTH"]   # 90
HORIZON     = conf["MAX_PREDICTION_LENGTH"] # 7
TARGET      = conf["TARGET_COL"]            # close
UNKNOWN_R   = conf["UNKNOWN_REALS"]
KNOWN_R     = conf["KNOWN_REALS"]
STATIC_CATS = conf["STATIC_CATS"]

# ── UPLOAD CSV ─────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload data saham (CSV)",
    type=["csv"],
    help="Nama file harus ADRO.csv, BBRI.csv, atau TLKM.csv"
)

if uploaded_file is None:
    st.info("Silakan upload file CSV untuk memulai.")
    st.stop()

# ── VALIDASI NAMA FILE / TICKER ────────────────────────────
ticker = Path(uploaded_file.name).stem.upper()

if ticker not in ALLOWED_TICKERS:
    st.error(
        f"❌ File **{uploaded_file.name}** tidak diterima.\n\n"
        f"Model hanya tersedia untuk 3 saham berikut. "
        f"Pastikan nama file **sama persis** (huruf kapital) dengan salah satu dari:\n\n"
        f"➡️ **ADRO.csv** | **BBRI.csv** | **TLKM.csv**"
    )
    st.stop()

st.success(f"✅ File diterima — Ticker: **{ticker}**")

# ── LOAD CSV ───────────────────────────────────────────────
@st.cache_data
def load_uploaded_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df

df = load_uploaded_csv(uploaded_file)

# ── VALIDASI KOLOM CSV ─────────────────────────────────────
required_cols = set(UNKNOWN_R + ['date'])
missing_cols  = required_cols - set(df.columns)
if missing_cols:
    st.error(
        f"❌ Kolom berikut tidak ditemukan di CSV: **{', '.join(sorted(missing_cols))}**\n\n"
        f"Pastikan CSV memiliki semua kolom yang dibutuhkan model."
    )
    st.stop()

# ── DATA HISTORIS ──────────────────────────────────────────
st.subheader(f"Data Historis: {ticker}")
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=df['date'],
    y=df[TARGET],
    name='Harga Close',
    line=dict(color='#1f77b4')
))
st.plotly_chart(fig_hist, use_container_width=True)

# ── TOMBOL PREDIKSI ────────────────────────────────────────
if st.button(f"Jalankan Prediksi {ticker}"):
    try:
        model = load_tft_model()

        with st.spinner("Menjalankan prediksi TFT..."):

            # ── SIAPKAN FITUR KALENDER ─────────────────────
            df_input = df.copy()
            df_input['ticker']         = ticker
            df_input['day_of_week']    = df_input['date'].dt.dayofweek
            df_input['month']          = df_input['date'].dt.month
            df_input['day_of_month']   = df_input['date'].dt.day
            df_input['week_of_year']   = df_input['date'].dt.isocalendar().week.astype(int)
            df_input['is_month_start'] = df_input['date'].dt.is_month_start.astype(int)
            df_input['is_month_end']   = df_input['date'].dt.is_month_end.astype(int)

            # ── NORMALISASI pakai scaler dari training ─────
            cols_to_scale = [c for c in scale_cols if c in df_input.columns]
            df_input[cols_to_scale] = scalers[ticker].transform(
                df_input[cols_to_scale].astype(float)
            )

            # ambil window terakhir SETELAH semua fitur & normalisasi siap
            predict_df = df_input.tail(MAX_ENCODER + HORIZON).copy().reset_index(drop=True)
            predict_df['time_idx'] = range(len(predict_df))

            # ── BUAT DATASET ───────────────────────────────
            dataset = build_prediction_dataset(model, predict_df)

            dataloader = dataset.to_dataloader(train=False, batch_size=1, num_workers=0)

        device = torch.device('mps')
        model = model.to(device)
        model.eval()

        with torch.no_grad():
            for batch in dataloader:
                x, _ = batch
                x = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in x.items()}
                raw_preds = model(x)
                break

        prediction_scaled = extract_point_prediction(raw_preds, model, HORIZON)
        prediction = inverse_scale_target(prediction_scaled, ticker, TARGET)

        actual_last_7 = df.tail(HORIZON)
        actual_vals   = actual_last_7[TARGET].values

        st.success(f"✅ Prediksi {ticker} Berhasil!")

        # ── VISUALISASI ────────────────────────────────────
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.tail(60)['date'], y=df.tail(60)[TARGET],
            name='Actual', line=dict(color='#1f77b4', width=1.8)
        ))
        fig.add_trace(go.Scatter(
            x=actual_last_7['date'], y=prediction,
            name='TFT Prediction', line=dict(color='orange', dash='dash', width=2.5)
        ))
        fig.update_layout(
            title=f"Perbandingan Prediksi vs Aktual - {ticker}",
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── METRIK EVALUASI ────────────────────────────────
        st.subheader("Metrik Evaluasi")
        tab_lw, tab_horizon = st.tabs(["7 Hari Terakhir", "Per Horizon"])

        mae_lw  = float(np.mean(np.abs(actual_vals - prediction)))
        rmse_lw = float(np.sqrt(np.mean((actual_vals - prediction) ** 2)))
        mape_lw = float(np.mean(np.abs((actual_vals - prediction) / actual_vals)) * 100)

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

        # ── VSN ────────────────────────────────────────────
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
                "Variabel":       labels[::-1],
                "Score Raw":      [round(importance_dict[l], 2) for l in labels[::-1]],
                "Kontribusi (%)": [round(p, 2) for p in pct[::-1]],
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
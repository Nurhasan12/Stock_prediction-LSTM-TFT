import os
from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import EncoderNormalizer
from utils.helper import load_assets

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

BASE_DIR = Path(__file__).parent
LSTM_DIR = (BASE_DIR.parent / "artifacts" / "lstm").resolve()
TFT_DIR = (BASE_DIR.parent / "artifacts" / "tft").resolve()
TFT_CKPT_DIR = TFT_DIR / "checkpoints"

ALLOWED_TICKERS = {"ADRO", "BBRI", "TLKM"}


@st.cache_data
def load_uploaded_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data
def load_tft_config() -> dict:
    with open(TFT_DIR / "config.json", "r") as f:
        return json.load(f)


@st.cache_data
def load_tft_scalers():
    return joblib.load(TFT_DIR / "scalers.pkl")


@st.cache_data
def load_tft_scale_cols():
    return joblib.load(TFT_DIR / "scale_cols.pkl")


@st.cache_resource
def load_tft_model() -> TemporalFusionTransformer:
    ckpt_files = sorted(TFT_CKPT_DIR.glob("*.ckpt"))
    if not ckpt_files:
        raise FileNotFoundError(f"Tidak ada file .ckpt di: {TFT_CKPT_DIR}")

    best_ckpt = max(ckpt_files, key=lambda f: f.stat().st_mtime)
    st.caption(f"Model TFT: {best_ckpt.name}")

    import functools

    original_load = torch.load
    torch.load = functools.partial(original_load, weights_only=False)
    try:
        model = TemporalFusionTransformer.load_from_checkpoint(
            str(best_ckpt),
            map_location="cpu",
        )
    finally:
        torch.load = original_load

    model = model.to(torch.device("mps"))
    model.eval()
    return model


def build_prediction_dataset(
    model: TemporalFusionTransformer,
    predict_df: pd.DataFrame,
    target: str,
    static_cats: list,
    max_encoder: int,
    horizon: int,
    known_r: list,
    unknown_r: list,
) -> TimeSeriesDataSet:
    params = getattr(model, "dataset_parameters", None)
    if params is not None:
        return TimeSeriesDataSet.from_parameters(
            params,
            predict_df,
            predict=True,
            stop_randomization=True,
        )

    return TimeSeriesDataSet(
        predict_df,
        time_idx="time_idx",
        target=target,
        group_ids=static_cats,
        max_encoder_length=max_encoder,
        max_prediction_length=horizon,
        time_varying_known_reals=known_r,
        time_varying_unknown_reals=unknown_r,
        static_categoricals=static_cats,
        target_normalizer=EncoderNormalizer(),
    )


def extract_point_prediction(raw_preds: dict, model: TemporalFusionTransformer) -> np.ndarray:
    pred_tensor = raw_preds["prediction"]

    try:
        pred_tensor = model.loss.to_prediction(pred_tensor)
    except Exception:
        pass

    pred_np = np.asarray(pred_tensor.detach().cpu().numpy())

    if pred_np.ndim == 3:
        pred_np = pred_np[:, :, pred_np.shape[-1] // 2]

    if pred_np.ndim == 2:
        pred_vec = pred_np[0]
    elif pred_np.ndim == 1:
        pred_vec = pred_np
    else:
        pred_vec = pred_np.reshape(-1)

    return np.asarray(pred_vec, dtype=float).reshape(-1)


def inverse_scale_target(pred_scaled: np.ndarray, ticker: str, target_col: str, scale_cols: list, scalers: dict) -> np.ndarray:
    pred_scaled = np.asarray(pred_scaled, dtype=float).reshape(-1)

    if target_col not in scale_cols:
        return pred_scaled

    scaler = scalers.get(ticker)
    if scaler is None:
        return pred_scaled

    target_idx = scale_cols.index(target_col)
    template = np.zeros((pred_scaled.shape[0], len(scale_cols)), dtype=float)
    template[:, target_idx] = pred_scaled

    try:
        inv_full = scaler.inverse_transform(template)
        return inv_full[:, target_idx]
    except Exception:
        try:
            return scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
        except Exception:
            return pred_scaled


def model_metrics(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100)
    return mae, rmse, mape


st.title("LSTM vs TFT Forecasting")

uploaded_file = st.file_uploader(
    "Upload data saham (CSV)",
    type=["csv"],
    help="Nama file harus ADRO.csv, BBRI.csv, atau TLKM.csv",
)

if uploaded_file is None:
    st.info("Silakan upload file CSV untuk memulai.")
    st.stop()

ticker = Path(uploaded_file.name).stem.upper()
if ticker not in ALLOWED_TICKERS:
    st.error(
        f"Ticker {ticker} tidak dikenali. Gunakan: ADRO.csv, BBRI.csv, atau TLKM.csv"
    )
    st.stop()

df = load_uploaded_csv(uploaded_file)

if "close" not in df.columns or "date" not in df.columns:
    st.error("CSV wajib memiliki kolom date dan close.")
    st.stop()

st.success(f"File diterima. Ticker: {ticker}")

fig_hist = go.Figure()
fig_hist.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["close"],
        name="Harga Close",
        line=dict(color="#1f77b4"),
    )
)
st.plotly_chart(fig_hist, use_container_width=True)

if st.button(f"Jalankan Prediksi LSTM + TFT ({ticker})"):
    try:
        with st.spinner("Menjalankan kedua model..."):
            # LSTM
            lstm_model, s_x, s_y, conf_lstm = load_assets(ticker, "lstm")
            lstm_required = set(conf_lstm["features"] + ["date", "close"])
            missing_lstm = lstm_required - set(df.columns)
            if missing_lstm:
                raise ValueError(f"Kolom LSTM belum lengkap: {sorted(missing_lstm)}")

            horizon_lstm = int(conf_lstm["horizon"])
            window_lstm = int(conf_lstm["window_size"])
            if len(df) < window_lstm + horizon_lstm:
                raise ValueError("Data terlalu pendek untuk window LSTM + horizon.")

            input_df = df.iloc[-(window_lstm + horizon_lstm): -horizon_lstm]
            scaled_input = s_x.transform(input_df[conf_lstm["features"]])
            input_3d = np.expand_dims(scaled_input, axis=0)
            pred_sc = lstm_model.predict(input_3d, verbose=0)
            pred_lstm = s_y.inverse_transform(pred_sc.reshape(-1, 1)).flatten()

            # TFT
            conf_tft = load_tft_config()
            tft_model = load_tft_model()
            tft_scalers = load_tft_scalers()
            tft_scale_cols = load_tft_scale_cols()

            max_encoder = int(conf_tft["MAX_ENCODER_LENGTH"])
            horizon_tft = int(conf_tft["MAX_PREDICTION_LENGTH"])
            target = conf_tft["TARGET_COL"]
            unknown_r = conf_tft["UNKNOWN_REALS"]
            known_r = conf_tft["KNOWN_REALS"]
            static_cats = conf_tft["STATIC_CATS"]

            required_tft = set(unknown_r + ["date"])
            missing_tft = required_tft - set(df.columns)
            if missing_tft:
                raise ValueError(f"Kolom TFT belum lengkap: {sorted(missing_tft)}")

            if len(df) < max_encoder + horizon_tft:
                raise ValueError("Data terlalu pendek untuk window encoder TFT + horizon.")

            df_tft = df.copy()
            df_tft["ticker"] = ticker
            df_tft["day_of_week"] = df_tft["date"].dt.dayofweek
            df_tft["month"] = df_tft["date"].dt.month
            df_tft["day_of_month"] = df_tft["date"].dt.day
            df_tft["week_of_year"] = df_tft["date"].dt.isocalendar().week.astype(int)
            df_tft["is_month_start"] = df_tft["date"].dt.is_month_start.astype(int)
            df_tft["is_month_end"] = df_tft["date"].dt.is_month_end.astype(int)

            cols_to_scale = [c for c in tft_scale_cols if c in df_tft.columns]
            df_tft[cols_to_scale] = tft_scalers[ticker].transform(
                df_tft[cols_to_scale].astype(float)
            )

            predict_df = df_tft.tail(max_encoder + horizon_tft).copy().reset_index(drop=True)
            predict_df["time_idx"] = range(len(predict_df))

            tft_dataset = build_prediction_dataset(
                tft_model,
                predict_df,
                target,
                static_cats,
                max_encoder,
                horizon_tft,
                known_r,
                unknown_r,
            )
            tft_loader = tft_dataset.to_dataloader(train=False, batch_size=1, num_workers=0)

            device = torch.device("mps")
            tft_model = tft_model.to(device)
            tft_model.eval()

            with torch.no_grad():
                for batch in tft_loader:
                    x, _ = batch
                    x = {
                        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                        for k, v in x.items()
                    }
                    raw_preds = tft_model(x)
                    break

            pred_tft_scaled = extract_point_prediction(raw_preds, tft_model)
            pred_tft = inverse_scale_target(
                pred_tft_scaled,
                ticker,
                target,
                tft_scale_cols,
                tft_scalers,
            )

            # Sinkronisasi horizon agar perbandingan adil
            n = int(min(len(pred_lstm), len(pred_tft)))
            pred_lstm = pred_lstm[:n]
            pred_tft = pred_tft[:n]
            actual_last = df.tail(n)
            actual_vals = actual_last["close"].values.astype(float)

        mae_lstm, rmse_lstm, mape_lstm = model_metrics(actual_vals, pred_lstm)
        mae_tft, rmse_tft, mape_tft = model_metrics(actual_vals, pred_tft)

        st.success("Prediksi LSTM dan TFT berhasil dijalankan.")

        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Scatter(
                x=df.tail(60)["date"],
                y=df.tail(60)["close"],
                name="Actual",
                line=dict(color="#1f77b4", width=1.8),
            )
        )
        fig_cmp.add_trace(
            go.Scatter(
                x=actual_last["date"],
                y=pred_lstm,
                name="LSTM",
                line=dict(color="#d62728", dash="dash", width=2.4),
            )
        )
        fig_cmp.add_trace(
            go.Scatter(
                x=actual_last["date"],
                y=pred_tft,
                name="TFT",
                line=dict(color="#ff7f0e", dash="dot", width=2.4),
            )
        )
        fig_cmp.update_layout(
            title=f"Perbandingan Prediksi LSTM vs TFT - {ticker}",
            hovermode="x unified",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        col_lstm, col_tft = st.columns(2)

        with col_lstm:
            st.subheader("LSTM")
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE (IDR)", f"{mae_lstm:.2f}")
            c2.metric("RMSE (IDR)", f"{rmse_lstm:.2f}")
            c3.metric("MAPE (%)", f"{mape_lstm:.4f}")

            lstm_df = pd.DataFrame(
                {
                    "Tanggal": actual_last["date"].dt.date.values,
                    "Aktual": actual_vals,
                    "Prediksi": pred_lstm.round(2),
                    "Selisih": (actual_vals - pred_lstm).round(2),
                }
            )
            st.dataframe(lstm_df, use_container_width=True, hide_index=True)

        with col_tft:
            st.subheader("TFT")
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE (IDR)", f"{mae_tft:.2f}")
            c2.metric("RMSE (IDR)", f"{rmse_tft:.2f}")
            c3.metric("MAPE (%)", f"{mape_tft:.4f}")

            tft_df = pd.DataFrame(
                {
                    "Tanggal": actual_last["date"].dt.date.values,
                    "Aktual": actual_vals,
                    "Prediksi": pred_tft.round(2),
                    "Selisih": (actual_vals - pred_tft).round(2),
                }
            )
            st.dataframe(tft_df, use_container_width=True, hide_index=True)

        st.subheader("Ringkasan Cepat")
        summary_df = pd.DataFrame(
            {
                "Model": ["LSTM", "TFT"],
                "MAE (IDR)": [round(mae_lstm, 2), round(mae_tft, 2)],
                "RMSE (IDR)": [round(rmse_lstm, 2), round(rmse_tft, 2)],
                "MAPE (%)": [round(mape_lstm, 4), round(mape_tft, 4)],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

st.divider()
st.caption("Comparison Module - LSTM vs TFT")

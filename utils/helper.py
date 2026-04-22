import streamlit as st
import tensorflow as tf
import joblib
import pandas as pd
import os

@st.cache_resource
def load_assets(ticker, model_type="lstm"):
    """Load LSTM model and scalers"""
    base_path = f"artifacts/{model_type}/{ticker}"
    model_path = os.path.join(base_path, f"{ticker}_best.keras")
    
    model = tf.keras.models.load_model(model_path)
    scaler_x = joblib.load(os.path.join(base_path, "scaler_X.joblib"))
    scaler_y = joblib.load(os.path.join(base_path, "scaler_y.joblib"))
    config = joblib.load(os.path.join(base_path, "config.joblib"))
    
    return model, scaler_x, scaler_y, config

def load_stock_data(ticker):
    """Load stock data from CSV"""
    df = pd.read_csv(f"data/{ticker}.csv")
    df['date'] = pd.to_datetime(df['date'])
    return df
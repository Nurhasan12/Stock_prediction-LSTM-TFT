import os
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf

# --- KONFIGURASI ---
ARTIFACTS_DIR = "artifacts/lstm"
DATA_DIR = "data"
TICKERS = ["ADRO", "BBRI", "TLKM"]

def test_prediction_pipeline():
    print("="*50)
    print("🚀 MULAI PENGECEKAN PIPELINE LOKAL (M4 GPU)")
    print("="*50)

    for ticker in TICKERS:
        print(f"\n🔍 CHECKING: {ticker}")
        
        try:
            # 1. Load Artifacts
            folder_path = os.path.join(ARTIFACTS_DIR, ticker)
            config = joblib.load(os.path.join(folder_path, "config.joblib"))
            scaler_X = joblib.load(os.path.join(folder_path, "scaler_X.joblib"))
            scaler_y = joblib.load(os.path.join(folder_path, "scaler_y.joblib"))
            model = tf.keras.models.load_model(os.path.join(folder_path, f"{ticker}_best.keras"))
            
            print(f"  [OK] Model & Scalers Loaded")

            # 2. Load Real Data (CSV)
            csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
            df = pd.read_csv(csv_path)
            
            # Ambil WINDOW_SIZE hari terakhir
            window_size = config['window_size']
            features = config['features']
            
            if len(df) < window_size:
                print(f"  [ERROR] Data {ticker}.csv terlalu pendek!")
                continue
                
            recent_data = df[features].tail(window_size)
            print(f"  [OK] Data {ticker}.csv Loaded ({len(recent_data)} baris terakhir)")

            # 3. Preprocessing (Scaling)
            input_scaled = scaler_X.transform(recent_data)
            # Reshape ke 3D: (1, window_size, n_features)
            input_3d = np.expand_dims(input_scaled, axis=0)

            # 4. Predict (Inference)
            # Verbose=0 supaya terminal tetap bersih
            pred_scaled = model.predict(input_3d, verbose=0)
            
            # 5. Denormalize
            # Karena multi-step (1, 7), kita flatten dulu lalu inverse
            prediction = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))
            prediction = prediction.flatten()

            print(f"  [OK] Prediksi 7 hari ke depan:")
            for i, p in enumerate(prediction, 1):
                print(f"       Hari {i}: Rp {p:,.2f}")

        except Exception as e:
            print(f"  [❌ ERROR] Terjadi kesalahan pada {ticker}: {e}")

    print("\n" + "="*50)
    print("🏁 PENGECEKAN SELESAI")
    print("="*50)

if __name__ == "__main__":
    test_prediction_pipeline()
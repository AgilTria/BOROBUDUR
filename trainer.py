import os
import json
import time
import uuid
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =====================
# PATHS (ABSOLUT)
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "borobudur.csv")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
JOB_FILE = os.path.join(JOBS_DIR, "job_status.json")

os.makedirs(ART_DIR, exist_ok=True)
os.makedirs(JOBS_DIR, exist_ok=True)

# =====================
# CONFIG (SESUAI COLAB)
# =====================
WINDOW = 12  # sesuai colab

FEATURES = [
    "domestik",
    "internasional",
    "rainfall (mm)",
    "temperatur (c)",
    "jumlah_event",
    "event_score",
]
TARGET = "total_visitor"

TRAIN_ROWS = 48  # 2018-2021 (48 bulan)
# TEST_ROWS = sisanya (2022-2023 = 24 bulan)


# =====================
# JSON SAFE (agar /job tidak 500)
# =====================
def _safe_num(x):
    try:
        if x is None:
            return None
        x = float(x)
        if math.isfinite(x):
            return x
        return None
    except Exception:
        return None


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (int, float, np.floating)):
        return _safe_num(obj)
    return obj


def _atomic_write_json(path: str, data: dict):
    data = _sanitize(data)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def write_job(status: str, message: str = "", job_id: str | None = None, **extra):
    payload = {
        "status": status,
        "message": message,
        "job_id": job_id or str(uuid.uuid4()),
        "updated_at": time.time(),
        **extra,
    }
    _atomic_write_json(JOB_FILE, payload)
    return payload


def read_job():
    if not os.path.exists(JOB_FILE):
        return {"status": "none"}
    try:
        with open(JOB_FILE, "r", encoding="utf-8") as f:
            txt = f.read().strip()
            if not txt:
                return {"status": "none"}
            return json.loads(txt)
    except Exception:
        return {"status": "none"}


# =====================
# DATA OPS
# =====================
def load_df() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # date dari tahun+bulan
    df["date"] = pd.to_datetime(
        df["tahun"].astype(int).astype(str) + "-" + df["bulan"].astype(int).astype(str) + "-01",
        errors="coerce",
    )
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def append_row(row: dict):
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)


# =====================
# WINDOWING (SESUAI COLAB)
# =====================
def create_window(X: np.ndarray, y: np.ndarray, window_size: int = 12):
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X[i : i + window_size])
        ys.append(y[i + window_size])
    return np.array(Xs), np.array(ys)


# =====================
# MODEL (Stacked LSTM - mirip colab)
# =====================
def build_model(n_features: int):
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(WINDOW, n_features)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(64),
            layers.Dropout(0.2),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# =====================
# TRAIN + SAVE (SESUAI COLAB)
# =====================
def train_and_save(job_id: str | None = None):
    job_id = job_id or str(uuid.uuid4())
    write_job("running", "Training started", job_id=job_id)

    try:
        df = load_df()
    except Exception as e:
        write_job("failed", f"Load data failed: {e}", job_id=job_id)
        return

    # validasi kolom
    missing_cols = [c for c in (FEATURES + [TARGET, "tahun", "bulan"]) if c not in df.columns]
    if missing_cols:
        write_job("failed", f"Kolom dataset kurang: {missing_cols}", job_id=job_id)
        return

    if len(df) < TRAIN_ROWS + WINDOW + 1:
        write_job(
            "failed",
            f"Data kurang untuk split 48/24 dan window {WINDOW}. Rows: {len(df)}",
            job_id=job_id,
        )
        return

    # =====================
    # SPLIT PERSIS COLAB
    # train = 48 baris pertama (2018-2021)
    # test  = sisanya (2022-2023)
    # =====================
    data = df[FEATURES + [TARGET]].copy()
    train = data.iloc[:TRAIN_ROWS]
    test = data.iloc[TRAIN_ROWS:]

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train = scaler_X.fit_transform(train[FEATURES].values.astype("float32"))
    y_train = scaler_y.fit_transform(train[[TARGET]].values.astype("float32"))

    X_test = scaler_X.transform(test[FEATURES].values.astype("float32"))
    y_test = scaler_y.transform(test[[TARGET]].values.astype("float32"))

    # windowing
    X_train_seq, y_train_seq = create_window(X_train, y_train, WINDOW)
    X_test_seq, y_test_seq = create_window(X_test, y_test, WINDOW)

    y_train_seq = y_train_seq.reshape(-1, 1)
    y_test_seq = y_test_seq.reshape(-1, 1)

    model = build_model(n_features=len(FEATURES))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6),
    ]

    try:
        model.fit(
            X_train_seq,
            y_train_seq,
            validation_split=0.2,  # mirip praktik colab
            epochs=200,
            batch_size=8,
            verbose=0,
            callbacks=callbacks,
        )
    except Exception as e:
        write_job("failed", f"Training failed: {e}", job_id=job_id)
        return

    # =====================
    # EVALUASI PERSIS COLAB
    # =====================
    try:
        test_loss, test_mae_scaled = model.evaluate(X_test_seq, y_test_seq, verbose=0)

        y_pred_scaled = model.predict(X_test_seq, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        y_true = scaler_y.inverse_transform(y_test_seq)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # MAPE PERSIS COLAB (tanpa masking)
        # WARNING: akan meledak jika ada y_true=0 di test set
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

    except Exception as e:
        write_job("failed", f"Evaluation failed: {e}", job_id=job_id)
        return

    # prediksi next month (pakai window terakhir dari data keseluruhan)
    try:
        X_all = scaler_X.transform(df[FEATURES].values.astype("float32"))
        X_last = X_all[-WINDOW:].reshape(1, WINDOW, len(FEATURES))
        next_scaled = model.predict(X_last, verbose=0)
        next_pred = float(scaler_y.inverse_transform(next_scaled)[0][0])
    except Exception:
        next_pred = None

    # save artifacts
    try:
        model.save(os.path.join(ART_DIR, "model.keras"))
        joblib.dump(scaler_X, os.path.join(ART_DIR, "x_scaler.pkl"))
        joblib.dump(scaler_y, os.path.join(ART_DIR, "y_scaler.pkl"))

        metrics = {
            "test_mse_scaled": float(test_loss),
            "test_mae_scaled": float(test_mae_scaled),
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "window": WINDOW,
        }
        latest_prediction = {
            "predicted_total_visitor_next_month": next_pred,
            "last_date_in_data": str(df["date"].iloc[-1].date()),
        }

        _atomic_write_json(os.path.join(ART_DIR, "metrics.json"), metrics)
        _atomic_write_json(os.path.join(ART_DIR, "latest_prediction.json"), latest_prediction)

        write_job(
            "done",
            "Training finished",
            job_id=job_id,
            metrics=metrics,
            latest_prediction=latest_prediction,
        )
    except Exception as e:
        write_job("failed", f"Saving artifacts failed: {e}", job_id=job_id)

import os
import uuid
import pandas as pd
import numpy as np
import json
from pydantic import BaseModel
import joblib
import tensorflow as tf
from trainer import load_df, forecast_single_month, FEATURES
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field


from trainer import (
    DATA_PATH,
    append_row,
    train_and_save,
    read_job,
)

app = FastAPI(title="Borobudur Forecast API")


# =====================
# SCHEMA INPUT
# =====================
class NewData(BaseModel):
    tahun: int = Field(..., ge=2000, le=2100)
    bulan: int = Field(..., ge=1, le=12)
    domestik: float
    internasional: float
    rainfall_mm: float = Field(..., alias="rainfall (mm)")
    temperatur_c: float = Field(..., alias="temperatur (c)")
    jumlah_event: float
    event_score: float
    total_visitor: float

class SingleForecastRequest(BaseModel):
    date: str  # "YYYY-MM-01"
    domestik: float
    internasional: float
    rainfall_mm: float
    temperatur_c: float
    jumlah_event: float
    event_score: float


    class Config:
        populate_by_name = True


# =====================
# ENDPOINTS
# =====================

@app.post("/forecast_single")
def forecast_single(req: SingleForecastRequest):
    ART_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

    model = tf.keras.models.load_model(os.path.join(ART_DIR, "model.keras"))
    scaler_x = joblib.load(os.path.join(ART_DIR, "x_scaler.pkl"))
    scaler_y = joblib.load(os.path.join(ART_DIR, "y_scaler.pkl"))

    df = load_df()

    future_factor = {
        "date": req.date,
        "domestik": req.domestik,
        "internasional": req.internasional,
        "rainfall (mm)": req.rainfall_mm,
        "temperatur (c)": req.temperatur_c,
        "jumlah_event": req.jumlah_event,
        "event_score": req.event_score,
    }

    result = forecast_single_month(
        model=model,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        df_full=df,
        future_factor=future_factor,
    )

    return result

@app.get("/forecast_by_month")
def forecast_by_month(month: str):
    """
    month: YYYY-MM-01 (hanya label, bukan input model)
    """
    ART_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

    pred_path = os.path.join(ART_DIR, "latest_prediction.json")
    if not os.path.exists(pred_path):
        raise HTTPException(
            status_code=404,
            detail="Forecast belum tersedia. Jalankan training dulu."
        )

    with open(pred_path, "r", encoding="utf-8") as f:
        pred = json.load(f)

    return {
        "forecast_month": month,
        "predicted_total_visitor": pred.get("predicted_total_visitor_next_month"),
        "based_on_last_data": pred.get("last_date_in_data"),
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/job")
def job_status():
    return read_job()


@app.get("/data")
def get_data(limit: int = 5000):
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(
        df["tahun"].astype(int).astype(str) + "-" + df["bulan"].astype(int).astype(str) + "-01",
        errors="coerce"
    )
    df = df.dropna(subset=["date"]).sort_values("date").tail(limit)

    # ✅ penting: ubah NaN/Inf jadi None agar JSON valid
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.where(pd.notnull(df), None)

    return df.to_dict(orient="records")


    # except FileNotFoundError:
    #     raise HTTPException(status_code=404, detail={"error": "CSV not found", "data_path": DATA_PATH})
    # except Exception as e:
    #     raise HTTPException(status_code=500, detail={"error": str(e), "data_path": DATA_PATH})

@app.get("/forecast")
def get_forecast():
    path = os.path.join(os.path.dirname(__file__), "artifacts", "forecast_series.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail={"error": "forecast_series.json not found. Train model first."})
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@app.post("/add_and_retrain")
def add_and_retrain(payload: NewData, background: BackgroundTasks):
    row = {
        "tahun": payload.tahun,
        "bulan": payload.bulan,
        "domestik": payload.domestik,
        "internasional": payload.internasional,
        "rainfall (mm)": payload.rainfall_mm,
        "temperatur (c)": payload.temperatur_c,
        "jumlah_event": payload.jumlah_event,
        "event_score": payload.event_score,
        "total_visitor": payload.total_visitor,
    }

    append_row(row)

    job_id = str(uuid.uuid4())
    background.add_task(train_and_save, job_id)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Data added. Training triggered automatically.",
    }

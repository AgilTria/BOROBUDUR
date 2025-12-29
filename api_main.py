import uuid
import numpy as np
import pandas as pd
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from trainer import DATA_PATH, append_row, train_and_save, read_job

app = FastAPI(title="Borobudur Forecast API")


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

    class Config:
        populate_by_name = True


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/job")
def job_status():
    return read_job()


@app.get("/data")
def get_data(limit: int = 5000):
    try:
        df = pd.read_csv(DATA_PATH)

        if "tahun" not in df.columns or "bulan" not in df.columns:
            raise HTTPException(
                status_code=400,
                detail={"error": "Missing columns tahun/bulan", "columns": list(df.columns)},
            )

        df["date"] = pd.to_datetime(
            df["tahun"].astype(int).astype(str) + "-" + df["bulan"].astype(int).astype(str) + "-01",
            errors="coerce",
        )
        df = df.dropna(subset=["date"]).sort_values("date").tail(limit)

        # JSON safe
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.where(pd.notnull(df), None)

        return df.to_dict(orient="records")

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"error": "CSV not found", "data_path": DATA_PATH})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": str(e), "data_path": DATA_PATH})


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

    return {"job_id": job_id, "status": "queued", "message": "Data added. Training triggered automatically."}

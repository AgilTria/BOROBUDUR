import os
import requests
import pandas as pd
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Borobudur Tourism Demand Forecasting", layout="wide")


def api_get(path: str):
    r = requests.get(f"{API_BASE}{path}", timeout=20)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict):
    return requests.post(f"{API_BASE}{path}", json=payload, timeout=30)


@st.cache_data(ttl=30)
def load_data_from_api():
    rows = api_get("/data?limit=5000")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df


def compute_kpis_all_years(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    if "date" not in df.columns or "total_visitor" not in df.columns:
        return None

    df = df.dropna(subset=["date"]).sort_values("date")

    total_all_years = float(df["total_visitor"].sum())
    avg_monthly = float(df["total_visitor"].mean())

    s = df.copy()
    s["month"] = s["date"].dt.month
    season = s.groupby("month")["total_visitor"].mean()
    peak_month_num = int(season.idxmax()) if len(season) else None

    return {
        "total_all_years": total_all_years,
        "avg_monthly": avg_monthly,
        "peak_month_num": peak_month_num,
    }


# session state
if "df" not in st.session_state:
    st.session_state.df = None
if "job" not in st.session_state:
    st.session_state.job = None


st.markdown(
    """
# 🛕 Borobudur Tourism Demand Forecasting
Real-time analytics and predictions for visitor trends at Borobudur Temple
"""
)
st.divider()


# Load job (metrics & pred)
job = {"status": "none"}
try:
    job = api_get("/job")
except Exception:
    pass

metrics = (job or {}).get("metrics", {})
latest_pred = (job or {}).get("latest_prediction", {})


# KPI (ALL YEARS) pakai df kalau sudah load
df = st.session_state.df
kpi = compute_kpis_all_years(df) if df is not None else None

c1, c2, c3, c4 = st.columns(4)

if kpi:
    c1.metric("Total Visitors (All Years)", f"{kpi['total_all_years']:,.0f}")
    c2.metric("Avg Monthly (All Years)", f"{kpi['avg_monthly']:,.0f}")
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    peak_text = month_names[kpi["peak_month_num"] - 1] if kpi["peak_month_num"] else "-"
    c4.metric("Peak Season", peak_text)
else:
    c1.metric("Total Visitors (All Years)", "Klik Load Data")
    c2.metric("Avg Monthly (All Years)", "Klik Load Data")
    c4.metric("Peak Season", "Klik Load Data")

c3.metric("Next Month Forecast", f"{latest_pred.get('predicted_total_visitor_next_month', 0):,.0f}")


tabs = st.tabs(["📊 Forecast Analysis", "📈 Monthly Trends", "🔁 Seasonality Pattern"])


with tabs[0]:
    st.subheader("Model Performance (sesuai Colab split 48/24, window 12)")
    if metrics:
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics.get('mae', 0):,.0f}")
        b.metric("RMSE", f"{metrics.get('rmse', 0):,.0f}")
        c.metric("MAPE", f"{metrics.get('mape', 0):.2f}%")
        st.caption(f"Train rows: {metrics.get('train_rows')} | Test rows: {metrics.get('test_rows')} | Window: {metrics.get('window')}")
    else:
        st.info("Belum ada training selesai. Tambah data + retrain atau jalankan retrain sekali.")

    st.subheader("External Factors")
    df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** untuk menampilkan grafik faktor eksternal.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
        cols = ["date", "rainfall (mm)", "temperatur (c)", "jumlah_event", "event_score"]
        if all(c in df.columns for c in cols):
            ext = df[cols].copy().set_index("date")
            st.line_chart(ext)
        else:
            st.warning(f"Kolom faktor eksternal tidak lengkap. Kolom tersedia: {list(df.columns)}")


with tabs[1]:
    st.subheader("Monthly Trends (Real Data)")
    df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** di bawah untuk memuat dataset & grafik.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
        if "total_visitor" in df.columns:
            st.markdown("**Total Visitors per Month**")
            st.line_chart(df.set_index("date")[["total_visitor"]])

            st.markdown("**Month-over-Month Growth (%)**")
            tmp = df[["date", "total_visitor"]].copy()
            tmp["mom_growth_pct"] = tmp["total_visitor"].pct_change() * 100
            tmp = tmp.dropna().set_index("date")
            st.bar_chart(tmp[["mom_growth_pct"]])

        if "domestik" in df.columns and "internasional" in df.columns:
            st.markdown("**Domestic vs International**")
            st.line_chart(df.set_index("date")[["domestik", "internasional"]])


with tabs[2]:
    st.subheader("Seasonality Pattern (Real Data)")
    df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** di bawah untuk memuat dataset & grafik.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
        if "total_visitor" in df.columns:
            s = df.copy()
            s["month"] = s["date"].dt.month
            season = s.groupby("month", as_index=False)["total_visitor"].mean().sort_values("month")
            season = season.set_index("month")
            st.bar_chart(season[["total_visitor"]])


st.divider()

st.subheader("📈 Dataset untuk Visualisasi")
if st.button("🔄 Load / Refresh Data"):
    with st.spinner("Mengambil data dari API..."):
        try:
            st.session_state.df = load_data_from_api()
            st.success("Data berhasil dimuat")
        except Exception as e:
            st.session_state.df = pd.DataFrame()
            st.error(f"Gagal load data: {e}")

st.divider()

st.subheader("➕ Input Data Baru & Retrain Model")

with st.form("input_form"):
    col1, col2, col3 = st.columns(3)
    tahun = col1.number_input("Tahun", 2000, 2100, 2024)
    bulan = col2.number_input("Bulan", 1, 12, 1)
    total_visitor = col3.number_input("Total Visitor (label)", min_value=0.0, value=0.0)

    col4, col5, col6 = st.columns(3)
    domestik = col4.number_input("Domestik", min_value=0.0, value=0.0)
    internasional = col5.number_input("Internasional", min_value=0.0, value=0.0)
    jumlah_event = col6.number_input("Jumlah Event", min_value=0.0, value=0.0)

    col7, col8, col9 = st.columns(3)
    rainfall = col7.number_input("Rainfall (mm)", min_value=0.0, value=0.0)
    temperatur = col8.number_input("Temperatur (°C)", value=25.0)
    event_score = col9.number_input("Event Score", value=0.0)

    submit = st.form_submit_button("🚀 Tambah Data + Retrain Otomatis")

if submit:
    payload = {
        "tahun": int(tahun),
        "bulan": int(bulan),
        "domestik": float(domestik),
        "internasional": float(internasional),
        "rainfall (mm)": float(rainfall),
        "temperatur (c)": float(temperatur),
        "jumlah_event": float(jumlah_event),
        "event_score": float(event_score),
        "total_visitor": float(total_visitor),
    }

    res = api_post("/add_and_retrain", payload)
    if res.status_code == 200:
        st.success("✅ Data ditambahkan & training otomatis dimulai")
        load_data_from_api.clear()
        st.session_state.df = None
        st.session_state.job = None
    else:
        st.error(res.text)

st.divider()

st.subheader("🔄 Status Training")
if st.button("Refresh Status"):
    try:
        st.session_state.job = api_get("/job")
    except Exception as e:
        st.session_state.job = {"status": "error", "message": str(e)}

job_state = st.session_state.job
if job_state:
    st.json(job_state)
else:
    st.info("Klik **Refresh Status** untuk melihat status training.")

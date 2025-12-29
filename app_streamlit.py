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
    # kalau error dari API berupa dict, kembalikan df kosong
    if isinstance(rows, dict) and "detail" in rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df

def load_forecast():
    return api_get("/forecast")
st.subheader("📅 Forecast 12 Bulan ke Depan")

try:
    fc = load_forecast()
    series = fc.get("series", [])
    if series:
        fdf = pd.DataFrame(series)
        fdf["date"] = pd.to_datetime(fdf["date"])
        fdf = fdf.set_index("date")
        st.line_chart(fdf[["forecast"]])
        st.dataframe(fdf.reset_index(), use_container_width=True)
    else:
        st.info("Forecast belum tersedia. Jalankan training dulu.")
except Exception as e:
    st.info("Forecast belum tersedia. Jalankan training dulu.")

def compute_kpis(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    if "date" not in df.columns or "total_visitor" not in df.columns:
        return None

    df = df.dropna(subset=["date"]).sort_values("date")

    # 🔥 TOTAL SELURUH TAHUN
    total_all_years = float(df["total_visitor"].sum())

    # rata-rata bulanan dari seluruh data
    avg_monthly = float(df["total_visitor"].mean())

    # peak season dari seluruh histori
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


# HEADER
st.markdown(
    """
# 🛕 Borobudur Tourism Demand Forecasting
Real-time analytics and predictions for visitor trends at Borobudur Temple
"""
)
st.divider()


# JOB (untuk prediksi & metrics)
job = {"status": "none"}
try:
    job = api_get("/job")
except Exception:
    pass

latest_pred = (job or {}).get("latest_prediction", {})
metrics = (job or {}).get("metrics", {})


# KPI REAL (kalau df sudah diload) + prediksi dari model
df = st.session_state.df
kpi = compute_kpis(df) if df is not None else None

c1, c2, c3, c4 = st.columns(4)

if kpi:
    c1.metric(
        "Total Visitors (All Years)",
        f"{kpi['total_all_years']:,.0f}"
    )
    c2.metric(
        "Avg Monthly (All Years)",
        f"{kpi['avg_monthly']:,.0f}"
    )

    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    peak_text = (
        month_names[kpi["peak_month_num"] - 1]
        if kpi["peak_month_num"]
        else "-"
    )
    c4.metric("Peak Season", peak_text)
else:
    c1.metric("Total Visitors (All Years)", "-")
    c2.metric("Avg Monthly", "-")
    c4.metric("Peak Season", "-")

# prediksi tetap dari model
c3.metric(
    "Next Month Forecast",
    f"{latest_pred.get('predicted_total_visitor_next_month', 0):,.0f}"
)

tabs = st.tabs(["📊 Forecast Analysis", "📈 Monthly Trends", "🔁 Seasonality Pattern"])


# TAB 1: metrics + external factors
with tabs[0]:
    st.subheader("Model Performance")
    if metrics:
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics.get('mae', 0):,.0f}")
        b.metric("RMSE", f"{metrics.get('rmse', 0):,.0f}")
        # c.metric("SMAPE", f"{metrics.get('smape', 0):.2f}%")
        mape_val = metrics.get("mape", None)
        if mape_val is None:
            c.metric("MAPE", "N/A")
        else:
            c.metric("MAPE", f"{mape_val:.2f}%")
    else:
        st.info("Belum ada training selesai (klik Refresh Status setelah train).")

    st.subheader("External Factors")
    df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** untuk menampilkan grafik faktor eksternal.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
    #     cols = ["date", "rainfall (mm)", "temperatur (c)", "jumlah_event", "event_score"]
    #     if all(c in df.columns for c in cols):
    #         ext = df[cols].copy().set_index("date")
    #         st.line_chart(ext)
    #     else:
    #         st.warning(f"Kolom faktor eksternal tidak lengkap. Kolom tersedia: {list(df.columns)}")
         df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** di bawah untuk memuat dataset & grafik.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
        if "total_visitor" in df.columns:
            st.markdown("**Total Visitors per Month**")
            st.line_chart(df.set_index("date")[["total_visitor"]])

# TAB 2: monthly trends
with tabs[1]:
    st.subheader("Monthly Trends (Real Data)")
    df = st.session_state.df
    if df is None:
        st.info("Klik **Load / Refresh Data** di bawah untuk memuat dataset & grafik.")
    elif df.empty:
        st.warning("Data kosong / gagal load dari API.")
    else:
        if "total_visitor" in df.columns:
        #     st.markdown("**Total Visitors per Month**")
        #     st.line_chart(df.set_index("date")[["total_visitor"]])
        
            st.markdown("**Month-over-Month Growth (%)**")
            tmp = df[["date", "total_visitor"]].copy()
            tmp["mom_growth_pct"] = tmp["total_visitor"].pct_change() * 100
            tmp = tmp.dropna().set_index("date")
            st.bar_chart(tmp[["mom_growth_pct"]])

        # if "domestik" in df.columns and "internasional" in df.columns:
        #     st.markdown("**Domestic vs International**")
        #     st.line_chart(df.set_index("date")[["domestik", "internasional"]])


# TAB 3: seasonality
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
            st.markdown("**Average Visitors by Month**")
            st.bar_chart(season[["total_visitor"]])


st.divider()

# LOAD DATA (manual) - NO LOOP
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

# FORM INPUT - hanya 1 form dan submit wajib ada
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

# JOB STATUS - manual refresh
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

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Dashboard Prediksi Iklim Sumatera",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.5rem;}
    .metric-card {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e6eaf0;
    }
    h1, h2, h3 {color: #15324b;}
</style>
""", unsafe_allow_html=True)

TITLE = "MACHINE LEARNING UNTUK MEMPREDIKSI PERUBAHAN IKLIM WILAYAH PESISIR PULAU SUMATERA"
STATIONS = ["Minangkabau", "Pesawaran", "Maritim Panjang"]
PREDICTORS = ["TN", "TX", "TAVG", "RH_AVG", "FF_X", "FF_AVG"]
TARGET = "RR"

# ============================================================
# FUNGSI PENGOLAHAN DATA
# ============================================================
def normalize_columns(df):
    """Membersihkan spasi pada nama kolom."""
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def prepare_monthly_data(df, date_col, station_col, station_name,
                         target_col, predictor_cols):
    """Membersihkan data harian dan mengagregasikannya menjadi data bulanan."""
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce", dayfirst=True)
    data = data.dropna(subset=[date_col])

    if station_col and station_col != "(Tidak ada kolom stasiun)":
        data = data[
            data[station_col].astype(str).str.strip().str.lower()
            == str(station_name).strip().lower()
        ]

    required = [target_col] + predictor_cols
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=[target_col])
    data = data.sort_values(date_col).set_index(date_col)

    # RR dijumlahkan per bulan; variabel meteorologi lainnya dirata-ratakan.
    aggregation = {target_col: "sum"}
    aggregation.update({col: "mean" for col in predictor_cols})
    monthly = data[required].resample("MS").agg(aggregation)
    monthly = monthly.dropna(subset=[target_col])

    return monthly


def make_features(monthly):
    """Membentuk fitur lag, rolling mean, dan variabel bulan siklik."""
    frame = monthly.copy()
    frame["month"] = frame.index.month
    frame["month_sin"] = np.sin(2 * np.pi * frame["month"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month"] / 12)

    for lag in [1, 2, 3]:
        frame[f"RR_lag{lag}"] = frame[TARGET].shift(lag)

    frame["RR_rolling_mean_3"] = frame[TARGET].shift(1).rolling(3).mean()
    return frame.dropna()


def make_model(n_estimators, random_state):
    """Model regresi dengan scaling dan Random Forest."""
    return Pipeline([
        ("scaler", MinMaxScaler()),
        ("model", RandomForestRegressor(

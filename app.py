"""
Dashboard Mitigasi Pesisir Jawa Barat (Streamlit)
Implementasi Deployment Bab 3 untuk Komparasi Algoritma ARIMA, Random Forest Regressor, dan LSTM.
Dirancang sederhana, terbuka tanpa login, serta mudah dipahami oleh masyarakat awam dan petugas KKP.
"""

from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache" / "matplotlib"))
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".cache" / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
(BASE_DIR / ".cache" / "matplotlib").mkdir(parents=True, exist_ok=True)
(BASE_DIR / ".cache" / "keras").mkdir(parents=True, exist_ok=True)

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA DOMAIN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Mitigasi Pesisir Jawa Barat",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

VULN_LEVELS = ["Ekstrem", "Tinggi", "Sedang", "Rendah"]
VULN_COLORS = {
    "Ekstrem": "#DC2626",
    "Tinggi": "#EA580C",
    "Sedang": "#D97706",
    "Rendah": "#16A34A",
}
VULN_DESC = {
    "Ekstrem": "Ekstrem (> 250 ha/bln)",
    "Tinggi": "Tinggi (> 130–250 ha/bln)",
    "Sedang": "Sedang (> 60–130 ha/bln)",
    "Rendah": "Rendah (≤ 60 ha/bln)",
}

MODEL_ORDER = ["ARIMA", "Random Forest", "LSTM"]
MODEL_LABELS = {
    "ARIMA": "ARIMA (p,d,q)",
    "Random Forest": "Random Forest Regressor",
    "LSTM": "Long Short-Term Memory (LSTM)",
}

FEATURE_META = {
    "target_roll_mean_3": {
        "label": "Rata-rata Kerusakan 3 Bulan Terakhir",
        "kategori": "Histori Temporal",
        "arti": "Pola akumulasi kerusakan pesisir dalam 3 bulan berturut-turut.",
    },
    "laju_penurunan_tanah_cm_thn": {
        "label": "Penurunan Muka Tanah (Land Subsidence)",
        "kategori": "Geologi & Geoteknik",
        "arti": "Kecepatan turunnya permukaan tanah pantai akibat pemadatan aluvial dan ekstraksi air tanah.",
    },
    "elevasi_rata_rata_m": {
        "label": "Elevasi / Ketinggian Daratan Pesisir",
        "kategori": "Geologi & Geoteknik",
        "arti": "Ketinggian rata-rata daratan dari permukaan laut; wilayah landai jauh lebih rentan rob.",
    },
    "panjang_tanggul_pengaman_km": {
        "label": "Panjang Tanggul Pengaman (Seawall)",
        "kategori": "Intervensi Infrastruktur",
        "arti": "Cakupan infrastruktur penahan ombak dan pasang surut yang sudah terbangun.",
    },
    "tinggi_gelombang_m": {
        "label": "Tinggi Gelombang Laut Signifikan",
        "kategori": "Oseanografi",
        "arti": "Energi gelombang laut yang mengikis garis pantai dan tebing pesisir.",
    },
    "tinggi_pasang_maks_m": {
        "label": "Tinggi Pasang Surut Maksimum",
        "kategori": "Oseanografi",
        "arti": "Puncak kenaikan muka air laut bulanan yang memicu luapan banjir rob.",
    },
    "curah_hujan_bulanan_mm": {
        "label": "Curah Hujan Bulanan",
        "kategori": "Klimatologi",
        "arti": "Volume hujan bulanan yang memperparah genangan saat bersamaan dengan pasang tinggi.",
    },
    "target_lag_2": {
        "label": "Kerusakan 2 Bulan Sebelumnya (Lag t-2)",
        "kategori": "Histori Temporal",
        "arti": "Dampak lanjutan kondisi kerusakan pesisir dari dua bulan sebelumnya.",
    },
    "target_lag_1": {
        "label": "Kerusakan 1 Bulan Sebelumnya (Lag t-1)",
        "kategori": "Histori Temporal",
        "arti": "Kondisi kerusakan bulan lalu yang memengaruhi kerentanan bulan berjalan.",
    },
    "suhu_permukaan_laut_c": {
        "label": "Suhu Permukaan Laut (SST)",
        "kategori": "Oseanografi",
        "arti": "Variasi suhu laut yang berkaitan dengan pola angin musim dan dinamika cuaca maritim.",
    },
    "panjang_garis_pantai_km": {
        "label": "Panjang Garis Pantai Administratif",
        "kategori": "Karakteristik Wilayah",
        "arti": "Total panjang pesisir daerah yang terpapar dinamika laut.",
    },
    "kecepatan_angin_knot": {
        "label": "Kecepatan Angin Permukaan",
        "kategori": "Klimatologi",
        "arti": "Dorongan angin laut yang membangkitkan gelombang tinggi dan limpasan pasang.",
    },
}


# ==============================================================================
# FUNGSI BANTU FORMAT & KATEGORI
# ==============================================================================
def classify_vulnerability(luas_ha: float) -> str:
    """Mengelompokkan luas kerusakan bulanan (ha) ke 4 kelas kerentanan."""
    if luas_ha > 250.0:
        return "Ekstrem"
    if luas_ha > 130.0:
        return "Tinggi"
    if luas_ha > 60.0:
        return "Sedang"
    return "Rendah"


def classify_mape(mape_pct: float) -> str:
    """Klasifikasi tingkat akurasi MAPE (Hyndman & Athanasopoulos, 2021)."""
    if mape_pct < 10.0:
        return "Akurasi Sangat Tinggi (<10%)"
    if mape_pct <= 20.0:
        return "Akurasi Baik (10%–20%)"
    if mape_pct <= 50.0:
        return "Akurasi Layak (20%–50%)"
    return "Tidak Akurat (>50%)"


def format_short_regency(nama_resmi: str) -> str:
    """Menyingkat 'Kabupaten X' menjadi 'Kab. X' agar ringkas di antarmuka."""
    return nama_resmi.replace("Kabupaten ", "Kab. ")


def format_horizon_years(horizon_months: int) -> str:
    """Memformat label rentang tahun proyeksi dari bulan Januari 2026."""
    end_year = 2026 + (horizon_months - 1) // 12
    end_month = ((horizon_months - 1) % 12) + 1
    if horizon_months % 12 == 0:
        if end_year == 2026:
            return "2026"
        return f"2026–{end_year}"
    return f"2026-01 s.d. {end_year}-{end_month:02d}"


def build_feature_label(fitur_name: str) -> tuple[str, str, str]:
    """Mengembalikan label ramah pengguna, kategori, dan arti faktor."""
    meta = FEATURE_META.get(fitur_name)
    if meta:
        return f"{meta['label']} ({fitur_name})", meta["kategori"], meta["arti"]
    if fitur_name.startswith("kab_"):
        return f"Identitas Wilayah {fitur_name.replace('kab_', '')}", "Wilayah", "Efek spesifik daerah."
    if fitur_name in ("bulan_sin", "bulan_cos"):
        return f"Siklus Musim Tahunan ({fitur_name})", "Klimatologi", "Pola musiman 12 bulanan."
    return fitur_name, "Lainnya", "Variabel pendukung model."


def inject_custom_css() -> None:
    """Menambahkan gaya visual bersih agar nyaman bagi masyarakat awam & petugas KKP."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #DCE5F0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #D9E2EC;
            border-left: 5px solid #0F4C81;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            min-height: 108px;
        }
        .kpi-title {
            font-size: 0.82rem;
            color: #475569;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.55rem;
            color: #0F172A;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 6px;
        }
        .info-banner {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 14px;
            color: #1E3A8A;
            font-size: 0.92rem;
        }
        .priority-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .priority-p1 {
            border-left: 6px solid #DC2626;
        }
        .priority-p2 {
            border-left: 6px solid #D97706;
        }
        .priority-selected {
            border-left: 6px solid #0F4C81;
            background: #F8FAFC;
        }
        .risk-pill {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            color: #FFFFFF;
            font-weight: 600;
            font-size: 0.78rem;
        }
        .sidebar-meta {
            background: #FFFFFF;
            border: 1px solid #D9E2EC;
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.82rem;
            color: #334155;
            margin-top: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: str, subtitle: str, accent: str = "#0F4C81") -> None:
    """Merender kartu metrik ringkas yang seragam."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {accent};">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PEMUATAN DATA & MODEL DENGAN CACHING (BAB 3.2.1.2 & 3.3.6)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_static_data() -> dict:
    """Memuat seluruh dataset CSV, hasil evaluasi, dan koordinat wilayah."""
    df_monthly = pd.read_csv(BASE_DIR / "dataset_pesisir_jabar_bulanan.csv").sort_values(
        ["id_kabupaten", "tahun", "bulan"]
    ).reset_index(drop=True)
    df_annual = pd.read_csv(BASE_DIR / "dataset_pesisir_jabar_tahunan.csv").sort_values(
        ["id_kabupaten", "tahun"]
    ).reset_index(drop=True)
    df_test_pred = pd.read_csv(BASE_DIR / "outputs" / "evaluation" / "test_predictions_comparison.csv")
    df_overall = pd.read_csv(BASE_DIR / "outputs" / "evaluation" / "overall_metrics_comparison.csv")
    df_per_kab = pd.read_csv(BASE_DIR / "outputs" / "evaluation" / "per_regency_metrics.csv")
    df_fi = pd.read_csv(BASE_DIR / "outputs" / "evaluation" / "feature_importance_rf.csv")

    with open(BASE_DIR / "artifacts" / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics_summary = json.load(f)
    with open(BASE_DIR / "koordinat_11_kab.json", "r", encoding="utf-8") as f:
        coords_df = pd.DataFrame(json.load(f))

    return {
        "monthly": df_monthly,
        "annual": df_annual,
        "test_pred": df_test_pred,
        "overall_metrics": df_overall,
        "per_kab_metrics": df_per_kab,
        "feature_importance": df_fi,
        "metrics_summary": metrics_summary,
        "coords": coords_df,
    }


CORE_PREDICTORS = [
    "panjang_garis_pantai_km",
    "elevasi_rata_rata_m",
    "curah_hujan_bulanan_mm",
    "kecepatan_angin_knot",
    "suhu_permukaan_laut_c",
    "tinggi_pasang_maks_m",
    "tinggi_gelombang_m",
    "laju_penurunan_tanah_cm_thn",
    "panjang_tanggul_pengaman_km",
]
TARGET_COL = "total_luas_kerusakan_hektar"


def _prepare_training_context() -> tuple[pd.DataFrame, list[str], list[str], object, list[int], int, dict]:
    """Menyiapkan data latih temporal 75% (2018–2023) untuk rekonstruksi portabel bila versi pustaka berbeda."""
    from sklearn.preprocessing import OneHotEncoder

    df = pd.read_csv(BASE_DIR / "dataset_pesisir_jabar_bulanan.csv").sort_values(
        ["id_kabupaten", "tahun", "bulan"]
    ).reset_index(drop=True)
    with open(BASE_DIR / "artifacts" / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics_summary = json.load(f)

    train_parts = []
    for _, grp in df.groupby("id_kabupaten", sort=False):
        g = grp.sort_values(["id_kabupaten", "tahun", "bulan"]).reset_index(drop=True)
        cut = int(round(len(g) * 0.75))
        train_parts.append(g.iloc[:cut].copy())
    train_df = pd.concat(train_parts, ignore_index=True)

    train_df["bulan_sin"] = np.sin(2.0 * np.pi * train_df["bulan"].astype(float) / 12.0)
    train_df["bulan_cos"] = np.cos(2.0 * np.pi * train_df["bulan"].astype(float) / 12.0)
    train_df["zona_pantura"] = (train_df["zona_pesisir"].str.lower() == "pantura").astype(float)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=float)
    ohe.fit(train_df[["id_kabupaten"]])
    kolom_ohe = [f"kab_{k}" for k in ohe.categories_[0]]
    train_df = pd.concat(
        [train_df, pd.DataFrame(ohe.transform(train_df[["id_kabupaten"]]), columns=kolom_ohe, index=train_df.index)],
        axis=1,
    )

    tp = metrics_summary["adaptive_temporal_params"]
    rf_lags = list(tp["rf_lags"])
    roll_w = int(tp["rf_rolling_window"])
    lag_cols = [f"target_lag_{l}" for l in rf_lags] + [f"target_roll_mean_{roll_w}"]
    exog_cols = CORE_PREDICTORS + ["bulan_sin", "bulan_cos", "zona_pantura"] + kolom_ohe
    rf_cols = exog_cols + lag_cols
    return train_df, exog_cols, rf_cols, ohe, rf_lags, roll_w, metrics_summary


def _rebuild_scaler_bundle(
    train_df: pd.DataFrame,
    exog_cols: list[str],
    rf_cols: list[str],
    ohe: object,
    rf_lags: list[int],
    metrics_summary: dict,
) -> dict:
    """Membangun ulang MinMaxScaler & OneHotEncoder secara deterministik pada data latih."""
    from sklearn.preprocessing import MinMaxScaler

    feature_scaler = MinMaxScaler(feature_range=(0, 1)).fit(train_df[exog_cols].to_numpy(dtype=float))
    target_scaler = MinMaxScaler(feature_range=(0, 1)).fit(train_df[[TARGET_COL]].to_numpy(dtype=float))
    return {
        "target_scaler": target_scaler,
        "feature_scaler": feature_scaler,
        "onehot_encoder": ohe,
        "lstm_exog_columns": exog_cols,
        "rf_feature_columns": rf_cols,
        "target_column": TARGET_COL,
        "lookback": int(metrics_summary["adaptive_temporal_params"]["lookback_lstm"]),
        "rf_lags": rf_lags,
        "frequency": metrics_summary.get("frequency", "monthly"),
    }


def _rebuild_arima_bundle(train_df: pd.DataFrame, metrics_summary: dict) -> dict:
    """Membangun ulang 11 model ARIMA berdasarkan orde (p,d,q) & trend di metrics_summary.json."""
    from statsmodels.tsa.arima.model import ARIMA

    arima_models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for item in metrics_summary["model_details"]["arima_orders"]:
            id_kab = item["id_kabupaten"]
            y_tr = (
                train_df[train_df["id_kabupaten"] == id_kab]
                .sort_values(["tahun", "bulan"])[TARGET_COL]
                .to_numpy(dtype=float)
            )
            fit = ARIMA(
                y_tr,
                order=tuple(item["order"]),
                trend=item["trend"],
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit()
            arima_models[id_kab] = {
                "regency_name": item["nama_kabupaten_kota"],
                "order": tuple(item["order"]),
                "trend": item["trend"],
                "aic": item["aic"],
                "fitted_model": fit,
            }
    return {"frequency": "monthly", "models_by_entity": arima_models}


def _rebuild_rf_bundle(
    train_df: pd.DataFrame,
    rf_cols: list[str],
    rf_lags: list[int],
    roll_w: int,
    metrics_summary: dict,
) -> dict:
    """Melatih ulang Random Forest deterministik bila joblib lintas versi scikit-learn tidak kompatibel."""
    from sklearn.ensemble import RandomForestRegressor

    lag_cols = [f"target_lag_{l}" for l in rf_lags] + [f"target_roll_mean_{roll_w}"]
    rf_parts = []
    for _, grp in train_df.groupby("id_kabupaten", sort=False):
        g = grp.sort_values(["id_kabupaten", "tahun", "bulan"]).copy()
        for l in rf_lags:
            g[f"target_lag_{l}"] = g[TARGET_COL].shift(l)
        g[f"target_roll_mean_{roll_w}"] = g[TARGET_COL].shift(1).rolling(roll_w).mean()
        rf_parts.append(g.dropna(subset=lag_cols))
    rf_train_df = pd.concat(rf_parts, ignore_index=True).sort_values(["id_kabupaten", "tahun", "bulan"])

    best_params = metrics_summary["model_details"]["random_forest"]["best_params"]
    rf_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=1)
    rf_model.fit(rf_train_df[rf_cols].to_numpy(dtype=float), rf_train_df[TARGET_COL].to_numpy(dtype=float))
    return {"model": rf_model, "best_params": best_params, "feature_columns": rf_cols}


def _load_lstm_portable() -> tf.keras.Model:
    """Memuat model LSTM dengan fallback bobot NumPy portabel lintas versi Keras/TF."""
    try:
        return tf.keras.models.load_model(BASE_DIR / "artifacts" / "model_lstm.keras", compile=False)
    except Exception:
        with open(BASE_DIR / "artifacts" / "metrics_summary.json", "r", encoding="utf-8") as f:
            metrics_summary = json.load(f)
        cfg = metrics_summary["model_details"]["lstm"]["best_config"]
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(int(cfg["lookback"]), int(cfg["n_features"]))),
                tf.keras.layers.LSTM(units=int(cfg["units"]), return_sequences=False),
                tf.keras.layers.Dropout(float(cfg["dropout"])),
                tf.keras.layers.Dense(1),
            ]
        )
        npz_path = BASE_DIR / "artifacts" / "lstm_weights_portable.npz"
        with np.load(npz_path) as npz:
            weights = [npz[f"w_{i}"] for i in range(len(npz.files))]
        model.set_weights(weights)
        return model


@st.cache_resource(show_spinner="Memuat model ARIMA, Random Forest, dan LSTM...")
def load_trained_artifacts() -> dict:
    """Memuat artefak model terlatih dengan fallback otomatis bila terjadi perbedaan versi pustaka."""
    ctx = None

    def get_ctx():
        nonlocal ctx
        if ctx is None:
            ctx = _prepare_training_context()
        return ctx

    try:
        scaler_bundle = joblib.load(BASE_DIR / "artifacts" / "scaler_minmax.joblib")
    except Exception:
        train_df, exog_cols, rf_cols, ohe, rf_lags, _, metrics_summary = get_ctx()
        scaler_bundle = _rebuild_scaler_bundle(train_df, exog_cols, rf_cols, ohe, rf_lags, metrics_summary)

    try:
        with open(BASE_DIR / "artifacts" / "model_arima.pkl", "rb") as f:
            arima_bundle = pickle.load(f)
    except Exception:
        train_df, _, _, _, _, _, metrics_summary = get_ctx()
        arima_bundle = _rebuild_arima_bundle(train_df, metrics_summary)

    try:
        rf_bundle = joblib.load(BASE_DIR / "artifacts" / "model_rf.joblib")
    except Exception:
        train_df, _, rf_cols, _, rf_lags, roll_w, metrics_summary = get_ctx()
        rf_bundle = _rebuild_rf_bundle(train_df, rf_cols, rf_lags, roll_w, metrics_summary)

    lstm_model = _load_lstm_portable()

    return {
        "scaler": scaler_bundle,
        "arima": arima_bundle,
        "rf": rf_bundle,
        "lstm": lstm_model,
    }


@st.cache_data(show_spinner="Menghitung proyeksi multi-model 2026–2028...")
def compute_all_forecasts_36m() -> pd.DataFrame:
    """
    Menghasilkan proyeksi 36 bulan ke depan (2026-01 s.d. 2028-12) untuk seluruh
    11 kabupaten/kota menggunakan artefak ARIMA, Random Forest, dan LSTM secara batched.
    """
    data = load_static_data()
    models = load_trained_artifacts()
    df = data["monthly"]

    scaler_bundle = models["scaler"]
    feature_scaler = scaler_bundle["feature_scaler"]
    target_scaler = scaler_bundle["target_scaler"]
    ohe = scaler_bundle["onehot_encoder"]
    exog_cols = scaler_bundle["lstm_exog_columns"]
    rf_cols = scaler_bundle["rf_feature_columns"]
    lookback = int(scaler_bundle["lookback"])
    ohe_cols = [f"kab_{k}" for k in ohe.categories_[0]]

    arima_models = models["arima"]["models_by_entity"]
    rf_model = models["rf"]["model"]
    lstm_model = models["lstm"]

    seasonal_cols = [
        "curah_hujan_bulanan_mm",
        "kecepatan_angin_knot",
        "suhu_permukaan_laut_c",
        "tinggi_pasang_maks_m",
        "tinggi_gelombang_m",
    ]
    horizon = 36
    regencies = sorted(df["id_kabupaten"].unique())

    seq_batch = []
    future_exog_scaled = {}
    future_raw = {}
    rf_histories = {}
    arima_forecasts = {}
    reg_meta = {}

    for id_kab in regencies:
        g = df[df["id_kabupaten"] == id_kab].sort_values(["tahun", "bulan"]).reset_index(drop=True)
        y_test = g[g["tahun"] >= 2024]["total_luas_kerusakan_hektar"].to_numpy(dtype=float)

        # 1. ARIMA: perbarui state dengan data uji 2024-2025 tanpa refit parameter
        fitted = arima_models[id_kab]["fitted_model"]
        updated_arima = fitted.append(y_test, refit=False)
        arima_forecasts[id_kab] = np.maximum(0.0, updated_arima.forecast(steps=horizon).astype(float))

        # 2. Susun fitur eksogen masa depan berbasis klimatologi musiman 2018-2025
        monthly_clim = g.groupby("bulan")[seasonal_cols].mean()
        subs_recent = float(g.tail(24)["laju_penurunan_tanah_cm_thn"].mean())
        tanggul_latest = float(g["panjang_tanggul_pengaman_km"].iloc[-1])
        garis_pantai = float(g["panjang_garis_pantai_km"].iloc[-1])
        elevasi = float(g["elevasi_rata_rata_m"].iloc[-1])
        zona = str(g["zona_pesisir"].iloc[-1])
        nama_kab = str(g["nama_kabupaten_kota"].iloc[-1])
        zona_pantura = float(zona.lower() == "pantura")
        ohe_vec = ohe.transform(pd.DataFrame({"id_kabupaten": [id_kab]}))[0]

        reg_meta[id_kab] = {"nama_kabupaten_kota": nama_kab, "zona_pesisir": zona}

        fut_rows = []
        for step in range(1, horizon + 1):
            year = 2026 + (step - 1) // 12
            month = ((step - 1) % 12) + 1
            row_d = {
                "periode": f"{year}-{month:02d}",
                "tahun": year,
                "bulan": month,
                "panjang_garis_pantai_km": garis_pantai,
                "elevasi_rata_rata_m": elevasi,
                "curah_hujan_bulanan_mm": float(monthly_clim.loc[month, "curah_hujan_bulanan_mm"]),
                "kecepatan_angin_knot": float(monthly_clim.loc[month, "kecepatan_angin_knot"]),
                "suhu_permukaan_laut_c": float(monthly_clim.loc[month, "suhu_permukaan_laut_c"]),
                "tinggi_pasang_maks_m": float(monthly_clim.loc[month, "tinggi_pasang_maks_m"]) + 0.005 * (year - 2025),
                "tinggi_gelombang_m": float(monthly_clim.loc[month, "tinggi_gelombang_m"]),
                "laju_penurunan_tanah_cm_thn": subs_recent,
                "panjang_tanggul_pengaman_km": tanggul_latest,
                "bulan_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
                "bulan_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
                "zona_pantura": zona_pantura,
            }
            for col_name, val in zip(ohe_cols, ohe_vec):
                row_d[col_name] = float(val)
            fut_rows.append(row_d)

        fut_df = pd.DataFrame(fut_rows)
        future_raw[id_kab] = fut_df
        future_exog_scaled[id_kab] = feature_scaler.transform(fut_df[exog_cols].to_numpy(dtype=float))

        # Konteks awal LSTM (6 bulan terakhir tahun 2025)
        g_tail = g.tail(lookback).copy()
        g_tail["bulan_sin"] = np.sin(2.0 * np.pi * g_tail["bulan"].astype(float) / 12.0)
        g_tail["bulan_cos"] = np.cos(2.0 * np.pi * g_tail["bulan"].astype(float) / 12.0)
        g_tail["zona_pantura"] = zona_pantura
        for col_name, val in zip(ohe_cols, ohe_vec):
            g_tail[col_name] = float(val)
        tail_x_s = feature_scaler.transform(g_tail[exog_cols].to_numpy(dtype=float))
        tail_y_s = target_scaler.transform(g_tail[["total_luas_kerusakan_hektar"]].to_numpy(dtype=float)).ravel()
        seq_batch.append(np.column_stack([tail_x_s, tail_y_s]))

        rf_histories[id_kab] = g["total_luas_kerusakan_hektar"].tail(3).tolist()

    # 3. LSTM batched rollout untuk 11 kabupaten sekaligus (36 langkah)
    seq_tensor = np.asarray(seq_batch, dtype=np.float32)
    lstm_preds = np.zeros((len(regencies), horizon), dtype=float)
    for step in range(horizon):
        y_hat_s = lstm_model(seq_tensor, training=False).numpy().reshape(-1, 1)
        y_hat_ha = np.maximum(0.0, target_scaler.inverse_transform(y_hat_s).ravel())
        lstm_preds[:, step] = y_hat_ha
        next_exog = np.asarray([future_exog_scaled[k][step] for k in regencies], dtype=np.float32)
        next_row = np.column_stack([next_exog, y_hat_s.ravel()]).astype(np.float32)
        seq_tensor = np.concatenate([seq_tensor[:, 1:, :], next_row[:, None, :]], axis=1)

    # 4. Random Forest batched rollout untuk 11 kabupaten sekaligus (36 langkah)
    rf_preds = np.zeros((len(regencies), horizon), dtype=float)
    for step in range(horizon):
        batch_x = []
        for id_kab in regencies:
            hist = rf_histories[id_kab]
            row_dict = future_raw[id_kab].iloc[step].to_dict()
            row_dict["target_lag_1"] = hist[-1]
            row_dict["target_lag_2"] = hist[-2]
            row_dict["target_roll_mean_3"] = float(np.mean(hist[-3:]))
            batch_x.append([row_dict[c] for c in rf_cols])
        y_rf_batch = np.maximum(0.0, rf_model.predict(np.asarray(batch_x, dtype=float)))
        rf_preds[:, step] = y_rf_batch
        for idx, id_kab in enumerate(regencies):
            rf_histories[id_kab].append(float(y_rf_batch[idx]))

    out_rows = []
    for idx, id_kab in enumerate(regencies):
        fut_df = future_raw[id_kab]
        for step in range(horizon):
            out_rows.append(
                {
                    "id_kabupaten": id_kab,
                    "nama_kabupaten_kota": reg_meta[id_kab]["nama_kabupaten_kota"],
                    "zona_pesisir": reg_meta[id_kab]["zona_pesisir"],
                    "step": step + 1,
                    "periode": fut_df.iloc[step]["periode"],
                    "tahun": int(fut_df.iloc[step]["tahun"]),
                    "bulan": int(fut_df.iloc[step]["bulan"]),
                    "pred_arima": round(float(arima_forecasts[id_kab][step]), 2),
                    "pred_rf": round(float(rf_preds[idx, step]), 2),
                    "pred_lstm": round(float(lstm_preds[idx, step]), 2),
                }
            )
    return pd.DataFrame(out_rows)


# ==============================================================================
# NAVIGASI SIDEBAR (WIREFRAME BAB 3)
# ==============================================================================
def render_sidebar(coords_df: pd.DataFrame) -> tuple[str, str, int]:
    """Menampilkan bilah sisi kontrol sesuai Wireframe Bab 3 (tanpa login)."""
    with st.sidebar:
        st.markdown("## 🌊 Dashboard Mitigasi\n**Pesisir Jawa Barat**")
        st.caption("Komparasi ARIMA, Random Forest & LSTM untuk KKP dan Masyarakat")
        st.divider()

        modul = st.radio(
            "Menu Navigasi",
            options=[
                "1. Proyeksi Tren Kerusakan",
                "2. Peta Kerentanan Wilayah",
                "3. Analisis Feature Importance",
                "4. Rekomendasi Mitigasi",
            ],
            index=0,
            label_visibility="collapsed",
        )
        st.divider()

        options_df = coords_df.sort_values("id_kabupaten").reset_index(drop=True)
        option_ids = options_df["id_kabupaten"].tolist()
        label_map = {
            row["id_kabupaten"]: f"{format_short_regency(row['nama_kabupaten_kota'])} ({row['zona_pesisir']})"
            for _, row in options_df.iterrows()
        }
        default_idx = option_ids.index("JB-04") if "JB-04" in option_ids else 0
        selected_id = st.selectbox(
            "Filter Wilayah (11 Kab/Kota)",
            options=option_ids,
            index=default_idx,
            format_func=lambda k: label_map[k],
            help="Pilih salah satu dari 11 kabupaten/kota pesisir Jawa Barat (6 Pantura, 5 Pansela).",
        )

        horizon = st.slider(
            "Horizon Proyeksi (Bulan)",
            min_value=6,
            max_value=36,
            value=24,
            step=1,
            help="Tentukan berapa bulan ke depan (mulai Jan 2026) yang ingin diproyeksikan.",
        )
        st.caption(f"Dipilih: **{horizon} Bulan ({format_horizon_years(horizon)})**")

        st.markdown(
            """
            <div class="sidebar-meta">
                <b>Info Pemodelan</b><br>
                • Dataset: 1.056 baris (2018–2025)<br>
                • Split Temporal: 75% : 25%<br>
                • Akses: Terbuka (Tanpa Login)
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("ℹ️ Panduan Singkat (Awam)"):
            st.markdown(
                """
                - **Hektar (ha):** Luas perkiraan area daratan/tambak yang terdampak abrasi dan banjir rob per bulan.
                - **3 Model:** *ARIMA* (pola linier), *Random Forest* (faktor lingkungan), dan *LSTM* (pola urutan waktu).
                - **Cara Pakai:** Pilih daerah di atas, geser horizon bulan, lalu lihat grafik, peta, faktor pemicu, dan langkah mitigasi.
                """
            )

    return modul, selected_id, horizon


# ==============================================================================
# MODUL 1: VISUALISASI TREN PROYEKSI KERUSAKAN PESISIR (WIREFRAME 3.7)
# ==============================================================================
def get_best_model_row(metrics_df: pd.DataFrame) -> pd.Series:
    """Mengambil baris model dengan RMSE terendah."""
    return metrics_df.sort_values("rmse", ascending=True).iloc[0]


def render_modul_proyeksi(data: dict, forecasts_df: pd.DataFrame, selected_id: str, horizon: int) -> None:
    """Merender Modul 1 sesuai Wireframe Gambar 3.7 & Black Box BB-01..BB-03."""
    st.subheader("Modul 1: Visualisasi Tren Proyeksi Kerusakan Pesisir")

    df_monthly = data["monthly"]
    df_annual = data["annual"]
    df_test_pred = data["test_pred"]
    df_overall = data["overall_metrics"]
    df_per_kab = data["per_kab_metrics"]
    coords_df = data["coords"]
    arima_orders = {
        item["id_kabupaten"]: item for item in data["metrics_summary"]["model_details"]["arima_orders"]
    }

    reg_coord = coords_df[coords_df["id_kabupaten"] == selected_id].iloc[0]
    nama_resmi = reg_coord["nama_kabupaten_kota"]
    zona = reg_coord["zona_pesisir"]
    reg_hist = df_monthly[df_monthly["id_kabupaten"] == selected_id].sort_values(["tahun", "bulan"])
    reg_test = df_test_pred[df_test_pred["id_kabupaten"] == selected_id].sort_values("periode")
    reg_fc = forecasts_df[
        (forecasts_df["id_kabupaten"] == selected_id) & (forecasts_df["step"] <= horizon)
    ].sort_values("periode")

    latest_avg_2025 = float(reg_hist[reg_hist["tahun"] == 2025]["total_luas_kerusakan_hektar"].mean())
    latest_risk = classify_vulnerability(latest_avg_2025)
    risk_color = VULN_COLORS[latest_risk]
    coast_km = float(reg_hist["panjang_garis_pantai_km"].iloc[-1])

    st.markdown(
        f"""
        <div class="info-banner">
            <b>Wilayah Aktif:</b> {nama_resmi} (Koridor <b>{zona}</b> • Garis Pantai <b>{coast_km:.1f} km</b> •
            Rata-rata Kerusakan 2025: <b>{latest_avg_2025:.1f} ha/bln</b>)
            &nbsp;<span class="risk-pill" style="background:{risk_color};">Status: {latest_risk}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scope_col, view_col = st.columns([1.3, 1.2])
    with scope_col:
        metric_scope = st.radio(
            "Cakupan Metrik Evaluasi",
            options=["Wilayah Terpilih (24 bln uji)", "Seluruh 11 Kab/Kota (264 sampel uji)"],
            horizontal=True,
        )
    with view_col:
        chart_window = st.radio(
            "Rentang Tampilan Grafik",
            options=["Fokus Uji & Proyeksi (2024–...)", "Semua Data (2018–...)"],
            index=1,
            horizontal=True,
        )

    reg_metrics = df_per_kab[df_per_kab["id_kabupaten"] == selected_id].copy()
    best_reg = get_best_model_row(reg_metrics)
    best_global = get_best_model_row(df_overall)

    active_metrics = reg_metrics if metric_scope.startswith("Wilayah") else df_overall
    active_best = best_reg if metric_scope.startswith("Wilayah") else best_global

    # 4 KPI Cards sesuai Wireframe 3.7
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Model Terbaik",
            str(active_best["model"]),
            f"Benchmark Global 11 Wilayah: {best_global['model']}",
            accent="#0F4C81",
        )
    with c2:
        render_kpi_card(
            "RMSE Terendah",
            f"{active_best['rmse']:.2f} ha",
            "Rata-rata selisih galat prediksi (lebih kecil lebih baik)",
            accent="#0D9488",
        )
    with c3:
        render_kpi_card(
            "MAPE Terbaik",
            f"{active_best['mape_pct']:.2f} %",
            str(active_best["mape_category"]),
            accent="#2563EB",
        )
    with c4:
        r2_val = float(active_best["r2"])
        r2_sub = (
            f"R² Global (264 sampel): {best_global['r2']:.2f} — Pola lintas wilayah kuat"
            if metric_scope.startswith("Wilayah")
            else "Menjelaskan 81,2% variasi kerusakan 11 pesisir Jabar"
        )
        render_kpi_card(
            "R-Squared (R²)",
            f"{r2_val:.2f}",
            r2_sub,
            accent="#4F46E5",
        )

    st.markdown("")

    # Grafik Komparasi Nilai Aktual vs Prediksi (Plotly Interaktif)
    fig = go.Figure()

    hist_plot = reg_hist if chart_window.startswith("Semua") else reg_hist[reg_hist["tahun"] >= 2024]
    fig.add_trace(
        go.Scatter(
            x=hist_plot["periode"],
            y=hist_plot["total_luas_kerusakan_hektar"],
            mode="lines",
            name="Aktual Historis (2018–2025)",
            line=dict(color="#0F172A", width=2.8),
            hovertemplate="<b>%{x}</b><br>Aktual: %{y:.1f} ha<extra></extra>",
        )
    )

    # Gabungkan periode uji (2024-2025) + proyeksi masa depan (2026+) agar garis bersambung mulus
    comb_periods = pd.concat([reg_test["periode"], reg_fc["periode"]], ignore_index=True)
    comb_lstm = pd.concat([reg_test["pred_lstm"], reg_fc["pred_lstm"]], ignore_index=True)
    comb_rf = pd.concat([reg_test["pred_rf"], reg_fc["pred_rf"]], ignore_index=True)
    comb_arima = pd.concat([reg_test["pred_arima"], reg_fc["pred_arima"]], ignore_index=True)

    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_lstm,
            mode="lines",
            name="LSTM (Proyeksi & Uji)",
            line=dict(color="#0D9488", width=2.4, dash="dash"),
            hovertemplate="<b>%{x}</b><br>LSTM: %{y:.1f} ha<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_rf,
            mode="lines",
            name="Random Forest (Proyeksi & Uji)",
            line=dict(color="#D97706", width=2.2, dash="dashdot"),
            hovertemplate="<b>%{x}</b><br>Random Forest: %{y:.1f} ha<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_arima,
            mode="lines",
            name="ARIMA (Proyeksi & Uji)",
            line=dict(color="#6366F1", width=2.0, dash="dot"),
            hovertemplate="<b>%{x}</b><br>ARIMA: %{y:.1f} ha<extra></extra>",
        )
    )

    # Garis pemisah fase uji & zona proyeksi masa depan
    if len(reg_fc) > 0:
        first_fc_period = str(reg_fc["periode"].iloc[0])
        last_fc_period = str(reg_fc["periode"].iloc[-1])
        fig.add_vrect(
            x0=first_fc_period,
            x1=last_fc_period,
            fillcolor="#E0F2FE",
            opacity=0.35,
            layer="below",
            line_width=0,
            annotation_text=f"Zona Proyeksi ({horizon} Bulan)",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#0369A1"),
        )
    if chart_window.startswith("Semua"):
        fig.add_vline(x="2024-01", line_width=1.4, line_dash="dash", line_color="#94A3B8")
        fig.add_annotation(
            x="2024-01",
            y=1.04,
            yref="paper",
            text="Mulai Uji (2024-01)",
            showarrow=False,
            font=dict(size=10.5, color="#475569"),
        )

    fig.update_layout(
        title=dict(
            text=f"Grafik Komparasi Nilai Aktual vs Prediksi — {nama_resmi} ({format_horizon_years(horizon)})",
            font=dict(size=15, color="#0F172A"),
        ),
        xaxis_title="Periode Waktu (Bulan)",
        yaxis_title="Total Luas Kerusakan (Hektar)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
        height=420,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    # Ringkasan Proyeksi Mudah Dibaca untuk Orang Awam & Petugas KKP
    best_fc_col = {"LSTM": "pred_lstm", "Random Forest": "pred_rf", "ARIMA": "pred_arima"}[str(best_reg["model"])]
    proj_mean = float(reg_fc[best_fc_col].mean())
    proj_max = float(reg_fc[best_fc_col].max())
    proj_peak_period = str(reg_fc.loc[reg_fc[best_fc_col].idxmax(), "periode"])
    proj_status = classify_vulnerability(proj_mean)
    delta_pct = ((proj_mean - latest_avg_2025) / max(latest_avg_2025, 1e-6)) * 100.0
    arah = "meningkat" if delta_pct > 2.0 else ("menurun" if delta_pct < -2.0 else "relatif stabil")

    st.info(
        f"**Ringkasan Proyeksi {horizon} Bulan ({format_horizon_years(horizon)}) untuk {nama_resmi}:** "
        f"Berdasarkan model paling akurat di wilayah ini (**{best_reg['model']}**), rata-rata kerusakan pesisir "
        f"diperkirakan sebesar **{proj_mean:.1f} ha/bulan** (status **{proj_status}**, {arah} {delta_pct:+.1f}% "
        f"dibanding rata-rata 2025). Puncak kerusakan bulanan diproyeksikan terjadi pada **{proj_peak_period}** "
        f"sebesar **{proj_max:.1f} ha**."
    )

    # Tabel Komparasi Metrik Evaluasi Model (Data Uji 2024-2025) sesuai Wireframe 3.7
    st.markdown("#### Tabel Komparasi Metrik Evaluasi Model (Data Uji 2024–2025)")
    order_tuple = tuple(arima_orders[selected_id]["order"]) if selected_id in arima_orders else ("p", "d", "q")
    display_df = active_metrics.copy()
    display_df["rank"] = display_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    display_df = display_df.sort_values("rank")
    display_df["Algoritma"] = display_df["model"].apply(
        lambda m: f"ARIMA {order_tuple}" if (m == "ARIMA" and metric_scope.startswith("Wilayah")) else MODEL_LABELS[m]
    )
    table_show = display_df[["Algoritma", "rmse", "mae", "mape_pct", "r2", "mape_category"]].rename(
        columns={
            "rmse": "RMSE (ha)",
            "mae": "MAE (ha)",
            "mape_pct": "MAPE (%)",
            "r2": "R²",
            "mape_category": "Kategori Akurasi (MAPE)",
        }
    )
    st.dataframe(
        table_show.style.format({"RMSE (ha)": "{:.2f}", "MAE (ha)": "{:.2f}", "MAPE (%)": "{:.2f}", "R²": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    with st.expander("📈 Lihat Konteks Tren Historis Tahunan (2010–2025)"):
        ann_reg = df_annual[df_annual["id_kabupaten"] == selected_id].sort_values("tahun")
        fig_ann = go.Figure()
        fig_ann.add_trace(
            go.Scatter(
                x=ann_reg["tahun"],
                y=ann_reg["total_luas_kerusakan_hektar"],
                mode="lines+markers",
                line=dict(color="#0F4C81", width=2.4),
                marker=dict(size=7),
                name="Kerusakan Tahunan (ha)",
            )
        )
        fig_ann.update_layout(
            title=f"Tren Akumulasi Kerusakan Tahunan {nama_resmi} (2010–2025)",
            xaxis_title="Tahun",
            yaxis_title="Total Luas Kerusakan (Hektar)",
            height=290,
            margin=dict(l=20, r=20, t=45, b=20),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_ann, width="stretch")


# ==============================================================================
# MODUL 2: PETA KERENTANAN WILAYAH PESISIR JAWA BARAT (WIREFRAME 3.8)
# ==============================================================================
def build_regency_status_table(data: dict, forecasts_df: pd.DataFrame, horizon: int, basis: str) -> pd.DataFrame:
    """Menyusun status kerentanan seluruh 11 kab/kota berdasarkan data 2025 atau proyeksi."""
    df_monthly = data["monthly"]
    df_per_kab = data["per_kab_metrics"]
    coords_df = data["coords"].copy()

    rows = []
    for _, c_row in coords_df.iterrows():
        id_kab = c_row["id_kabupaten"]
        hist_kab = df_monthly[df_monthly["id_kabupaten"] == id_kab]
        fc_kab = forecasts_df[(forecasts_df["id_kabupaten"] == id_kab) & (forecasts_df["step"] <= horizon)]

        # Pilih prediksi dari model terbaik untuk kabupaten tersebut
        best_m = str(get_best_model_row(df_per_kab[df_per_kab["id_kabupaten"] == id_kab])["model"])
        fc_col = {"LSTM": "pred_lstm", "Random Forest": "pred_rf", "ARIMA": "pred_arima"}[best_m]

        avg_2025 = float(hist_kab[hist_kab["tahun"] == 2025]["total_luas_kerusakan_hektar"].mean())
        avg_proj = float(fc_kab[fc_col].mean())
        nilai_utama = avg_proj if basis.startswith("Proyeksi") else avg_2025
        status = classify_vulnerability(nilai_utama)

        rows.append(
            {
                "id_kabupaten": id_kab,
                "nama_kabupaten_kota": c_row["nama_kabupaten_kota"],
                "label_singkat": c_row["label_singkat"],
                "zona_pesisir": c_row["zona_pesisir"],
                "lat": float(c_row["lat"]),
                "lon": float(c_row["lon"]),
                "lokasi_pantau": c_row["lokasi_pantau"],
                "karakteristik": c_row["karakteristik"],
                "panjang_garis_pantai_km": float(hist_kab["panjang_garis_pantai_km"].iloc[-1]),
                "elevasi_rata_rata_m": float(hist_kab["elevasi_rata_rata_m"].iloc[-1]),
                "subsidence_cm_thn": float(hist_kab.tail(12)["laju_penurunan_tanah_cm_thn"].mean()),
                "kerusakan_2025_ha": round(avg_2025, 1),
                "proyeksi_ha": round(avg_proj, 1),
                "kerusakan_aktif_ha": round(nilai_utama, 1),
                "status_kerentanan": status,
                "model_terbaik": best_m,
            }
        )
    return pd.DataFrame(rows)


def render_modul_peta(data: dict, forecasts_df: pd.DataFrame, selected_id: str, horizon: int) -> None:
    """Merender Modul 2 sesuai Wireframe Gambar 3.8 & Black Box BB-04."""
    st.subheader("Modul 2: Peta Kerentanan Wilayah Pesisir Jawa Barat")

    ctrl_col1, ctrl_col2 = st.columns([1.4, 1.0])
    with ctrl_col1:
        basis_peta = st.radio(
            "Basis Penilaian Kerentanan pada Peta",
            options=[
                f"Proyeksi Horizon Terpilih ({horizon} Bulan: {format_horizon_years(horizon)})",
                "Data Aktual Terakhir (Tahun 2025)",
            ],
            horizontal=True,
        )
    with ctrl_col2:
        mode_peta = st.radio(
            "Tampilan Latar Peta",
            options=["Peta Geografis (OSM)", "Skema Koridor Pesisir (Offline)"],
            horizontal=True,
        )

    status_df = build_regency_status_table(data, forecasts_df, horizon, basis_peta)

    fig = go.Figure()
    is_geo = mode_peta.startswith("Peta Geografis")

    # Garis koridor Pantura & Pansela sebagai panduan visual posisi pantai
    for zona_name, line_color in [("Pantura", "#1D4ED8"), ("Pansela", "#0F766E")]:
        z_sub = status_df[status_df["zona_pesisir"] == zona_name].sort_values("lon")
        if is_geo:
            fig.add_trace(
                go.Scattermap(
                    lat=z_sub["lat"],
                    lon=z_sub["lon"],
                    mode="lines",
                    line=dict(width=2, color=line_color),
                    name=f"Koridor {zona_name}",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=z_sub["lon"],
                    y=z_sub["lat"],
                    mode="lines",
                    line=dict(width=2, color=line_color, dash="dot"),
                    name=f"Koridor {zona_name}",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Titik kerentanan per level risiko agar legenda jelas & seragam
    for level in VULN_LEVELS:
        sub = status_df[status_df["status_kerentanan"] == level]
        if sub.empty:
            continue
        customdata = np.stack(
            [
                sub["nama_kabupaten_kota"],
                sub["zona_pesisir"],
                sub["lokasi_pantau"],
                sub["kerusakan_aktif_ha"],
                sub["status_kerentanan"],
                sub["panjang_garis_pantai_km"],
                sub["karakteristik"],
            ],
            axis=-1,
        )
        hover_tpl = (
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Titik Pantau: %{customdata[2]}<br>"
            "Estimasi Kerusakan: <b>%{customdata[3]:.1f} ha/bln</b><br>"
            "Status Kerentanan: <b>%{customdata[4]}</b><br>"
            "Garis Pantai: %{customdata[5]:.1f} km<br>"
            "Karakteristik: %{customdata[6]}<extra></extra>"
        )
        sizes = np.clip(sub["kerusakan_aktif_ha"] * 0.12 + 12, 14, 30)
        if is_geo:
            fig.add_trace(
                go.Scattermap(
                    lat=sub["lat"],
                    lon=sub["lon"],
                    mode="markers+text",
                    marker=dict(size=sizes, color=VULN_COLORS[level], opacity=0.92),
                    text=sub["label_singkat"],
                    textposition="top center",
                    textfont=dict(size=11, color="#0F172A"),
                    name=VULN_DESC[level],
                    customdata=customdata,
                    hovertemplate=hover_tpl,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=sub["lon"],
                    y=sub["lat"],
                    mode="markers+text",
                    marker=dict(
                        size=sizes,
                        color=VULN_COLORS[level],
                        line=dict(width=1.5, color="#FFFFFF"),
                    ),
                    text=sub["label_singkat"],
                    textposition="top center",
                    textfont=dict(size=11, color="#0F172A"),
                    name=VULN_DESC[level],
                    customdata=customdata,
                    hovertemplate=hover_tpl,
                )
            )

    # Penanda lingkaran luar untuk wilayah terpilih di sidebar
    sel_row = status_df[status_df["id_kabupaten"] == selected_id].iloc[0]
    if is_geo:
        fig.add_trace(
            go.Scattermap(
                lat=[sel_row["lat"]],
                lon=[sel_row["lon"]],
                mode="markers",
                marker=dict(size=32, color="#0F4C81", opacity=0.35),
                name=f"Terpilih: {sel_row['label_singkat']}",
                hoverinfo="skip",
            )
        )
        fig.update_layout(
            map=dict(
                style="open-street-map",
                center=dict(lat=-6.88, lon=107.65),
                zoom=7.0,
            ),
            height=470,
            margin=dict(l=10, r=10, t=45, b=10),
            title=dict(text="Peta Sebaran Titik Kerentanan 11 Kabupaten/Kota (Pantura & Pansela)", font=dict(size=15)),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[sel_row["lon"]],
                y=[sel_row["lat"]],
                mode="markers",
                marker=dict(size=32, color="rgba(15,76,129,0.15)", line=dict(width=3, color="#0F4C81")),
                name=f"Terpilih: {sel_row['label_singkat']}",
                hoverinfo="skip",
            )
        )
        fig.update_layout(
            title=dict(text="Peta Skema Sebaran Titik Kerentanan 11 Kabupaten/Kota (Pantura & Pansela)", font=dict(size=15)),
            xaxis_title="Bujur Timur (°BT)",
            yaxis_title="Lintang Selatan (°LS)",
            xaxis=dict(range=[106.2, 109.0], showgrid=True, gridcolor="#E2E8F0"),
            yaxis=dict(range=[-8.05, -5.75], showgrid=True, gridcolor="#E2E8F0"),
            height=460,
            margin=dict(l=20, r=20, t=45, b=20),
            plot_bgcolor="#F8FAFC",
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Arahkan kursor (hover) ke titik wilayah pada peta untuk melihat detail luas kerusakan dan status kerentanan."
    )

    # Tabel Ringkasan Status Kerentanan per Koridor Pesisir (Wireframe 3.8)
    st.markdown("#### Ringkasan Status Kerentanan per Koridor Pesisir")
    pantura_df = status_df[status_df["zona_pesisir"] == "Pantura"]
    pansela_df = status_df[status_df["zona_pesisir"] == "Pansela"]
    corridor_summary = pd.DataFrame(
        [
            {
                "Zona Pesisir": "Pantura",
                "Jumlah Wilayah": f"{len(pantura_df)} Wilayah",
                "Total Garis Pantai": f"{pantura_df['panjang_garis_pantai_km'].sum():.1f} km",
                "Rata-rata Kerusakan": f"{pantura_df['kerusakan_aktif_ha'].mean():.1f} ha/bln",
                "Dominasi Ancaman": "Banjir Rob, Land Subsidence, Abrasi",
            },
            {
                "Zona Pesisir": "Pansela",
                "Jumlah Wilayah": f"{len(pansela_df)} Wilayah",
                "Total Garis Pantai": f"{pansela_df['panjang_garis_pantai_km'].sum():.1f} km",
                "Rata-rata Kerusakan": f"{pansela_df['kerusakan_aktif_ha'].mean():.1f} ha/bln",
                "Dominasi Ancaman": "Gelombang Tinggi Samudra Hindia & Abrasi",
            },
        ]
    )
    st.dataframe(corridor_summary, width="stretch", hide_index=True)

    with st.expander("📋 Lihat Rincian Peringkat Kerentanan Seluruh 11 Kabupaten/Kota"):
        ranked = status_df.sort_values("kerusakan_aktif_ha", ascending=False)[
            [
                "nama_kabupaten_kota",
                "zona_pesisir",
                "lokasi_pantau",
                "panjang_garis_pantai_km",
                "kerusakan_2025_ha",
                "proyeksi_ha",
                "status_kerentanan",
                "model_terbaik",
            ]
        ].rename(
            columns={
                "nama_kabupaten_kota": "Kabupaten / Kota",
                "zona_pesisir": "Zona",
                "lokasi_pantau": "Titik Pantau",
                "panjang_garis_pantai_km": "Garis Pantai (km)",
                "kerusakan_2025_ha": "Aktual 2025 (ha/bln)",
                "proyeksi_ha": f"Proyeksi {horizon} Bln (ha/bln)",
                "status_kerentanan": "Status Kerentanan",
                "model_terbaik": "Model Terbaik",
            }
        )
        st.dataframe(ranked, width="stretch", hide_index=True)


# ==============================================================================
# MODUL 3: ANALISIS FEATURE IMPORTANCE FAKTOR PEMICU (WIREFRAME 3.9)
# ==============================================================================
def render_modul_feature_importance(data: dict, selected_id: str) -> None:
    """Merender Modul 3 sesuai Wireframe Gambar 3.9 & Black Box BB-05."""
    st.subheader("Modul 3: Analisis Feature Importance Faktor Pemicu")

    df_fi = data["feature_importance"].copy()
    df_monthly = data["monthly"]
    coords_df = data["coords"]
    reg_name = coords_df[coords_df["id_kabupaten"] == selected_id].iloc[0]["nama_kabupaten_kota"]

    mode_fi = st.radio(
        "Filter Faktor Pemicu yang Ditampilkan",
        options=[
            "Semua Fitur Model Random Forest (Top 10)",
            "Faktor Fisik, Geologi & Lingkungan Saja (Tanpa Histori Lag)",
        ],
        horizontal=True,
    )

    if mode_fi.startswith("Faktor Fisik"):
        non_physical = {"target_roll_mean_3", "target_lag_1", "target_lag_2", "bulan_sin", "bulan_cos", "zona_pantura"}
        fi_filtered = df_fi[~df_fi["fitur"].isin(non_physical) & ~df_fi["fitur"].str.startswith("kab_")].copy()
        fi_filtered["importance_pct"] = (
            fi_filtered["importance"] / fi_filtered["importance"].sum() * 100.0
        ).round(2)
        chart_title = "Peringkat Faktor Fisik & Lingkungan Dominan (Dinormalisasi 100%)"
    else:
        fi_filtered = df_fi.head(10).copy()
        chart_title = "Peringkat Faktor Dominan Pemicu Kerusakan Pesisir (Random Forest MDI)"

    fi_filtered = fi_filtered.sort_values("importance_pct", ascending=False).head(10).reset_index(drop=True)
    meta_tuples = fi_filtered["fitur"].apply(build_feature_label)
    fi_filtered["label_ramah"] = [t[0] for t in meta_tuples]
    fi_filtered["kategori"] = [t[1] for t in meta_tuples]
    fi_filtered["arti"] = [t[2] for t in meta_tuples]

    # Urutan balik untuk horizontal bar chart agar peringkat #1 di paling atas
    plot_df = fi_filtered.iloc[::-1].copy()
    fig = go.Figure(
        go.Bar(
            x=plot_df["importance_pct"],
            y=plot_df["label_ramah"],
            orientation="h",
            marker=dict(
                color=plot_df["importance_pct"],
                colorscale=[[0.0, "#94A3B8"], [0.5, "#0D9488"], [1.0, "#0F4C81"]],
            ),
            text=[f"{v:.2f}%" for v in plot_df["importance_pct"]],
            textposition="outside",
            customdata=np.stack([plot_df["kategori"], plot_df["arti"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>Kontribusi: <b>%{x:.2f}%</b><br>Kategori: %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        )
    )
    max_x = float(plot_df["importance_pct"].max()) if len(plot_df) else 35.0
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=15, color="#0F172A")),
        xaxis_title="Skor Kontribusi Kepentingan (%)",
        yaxis_title="",
        xaxis=dict(range=[0, max_x * 1.18], showgrid=True, gridcolor="#E2E8F0"),
        height=440,
        margin=dict(l=15, r=30, t=55, b=25),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, width="stretch")

    # Panel Interpretasi Analitik Faktor Dominan (Wireframe 3.9)
    st.markdown("#### Interpretasi Analitik Faktor Dominan")
    st.markdown(
        """
        <div class="priority-card priority-selected">
            Panel ini menampilkan peringkat kontribusi faktor <b>oseanografi</b> (tinggi gelombang &amp; pasang surut),
            <b>geologi/geoteknik</b> (penurunan muka tanah/<i>land subsidence</i> &amp; elevasi daratan),
            <b>klimatologi</b> (curah hujan &amp; angin), serta <b>intervensi fisik tanggul</b> terhadap total luas
            kerusakan pesisir guna mendukung kebijakan mitigasi KKP, SDG 13/14, dan Ekonomi Biru
            (<i>evidence-based policy</i>).<br><br>
            <b>Temuan Kunci Model Random Forest:</b> Empat faktor teratas—yakni memori akumulasi kerusakan 3 bulan
            (<b>32,07%</b>), laju penurunan muka tanah (<b>22,74%</b>), ketinggian daratan (<b>21,35%</b>), dan panjang
            tanggul pengaman (<b>11,98%</b>)—menyumbang lebih dari <b>88%</b> kekuatan prediksi model. Artinya,
            penurunan tanah dan kerendahan pantai merupakan pemicu struktural utama yang perlu ditangani jangka panjang.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Profil kondisi fisik daerah terpilih vs rata-rata Jabar agar awam paham mengapa daerahnya rentan
    reg_latest = df_monthly[df_monthly["id_kabupaten"] == selected_id].tail(12)
    jabar_latest = df_monthly[df_monthly["tahun"] == 2025]
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card(
            f"Penurunan Tanah ({format_short_regency(reg_name)})",
            f"{reg_latest['laju_penurunan_tanah_cm_thn'].mean():.2f} cm/thn",
            f"Rata-rata Jabar: {jabar_latest['laju_penurunan_tanah_cm_thn'].mean():.2f} cm/thn",
            accent="#DC2626",
        )
    with p2:
        render_kpi_card(
            "Elevasi Daratan Rata-rata",
            f"{reg_latest['elevasi_rata_rata_m'].mean():.1f} m",
            f"Rata-rata Jabar: {jabar_latest['elevasi_rata_rata_m'].mean():.1f} m",
            accent="#D97706",
        )
    with p3:
        render_kpi_card(
            "Panjang Tanggul Terpasang",
            f"{reg_latest['panjang_tanggul_pengaman_km'].iloc[-1]:.2f} km",
            f"Dari {reg_latest['panjang_garis_pantai_km'].iloc[-1]:.1f} km garis pantai",
            accent="#0D9488",
        )
    with p4:
        render_kpi_card(
            "Gelombang & Pasang Maks",
            f"{reg_latest['tinggi_gelombang_m'].mean():.2f} m / {reg_latest['tinggi_pasang_maks_m'].max():.2f} m",
            "Rata-rata tinggi gelombang / puncak pasang",
            accent="#0F4C81",
        )


# ==============================================================================
# MODUL 4: REKOMENDASI PRIORITAS MITIGASI INFRASTRUKTUR (WIREFRAME 3.10)
# ==============================================================================
def build_mitigation_export_df(status_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Menyusun tabel ringkasan rekomendasi mitigasi siap unduh (CSV) bagi pihak KKP."""
    export_rows = []
    for _, r in status_df.sort_values("kerusakan_aktif_ha", ascending=False).iterrows():
        is_pantura = r["zona_pesisir"] == "Pantura"
        prioritas = (
            "Prioritas 1 (Hotspot Pantura)"
            if r["id_kabupaten"] in {"JB-04", "JB-01", "JB-02"}
            else (
                "Prioritas 2 (Hotspot Pansela)"
                if r["id_kabupaten"] in {"JB-07", "JB-09", "JB-11"}
                else f"Prioritas 3 (Pemantauan {r['zona_pesisir']})"
            )
        )
        rekomendasi = (
            "Pembangunan/peninggian tanggul laut (seawall) & revetment; rehabilitasi sabuk hijau mangrove; pengendalian ekstraksi air tanah."
            if is_pantura
            else "Pemasangan pemecah gelombang (breakwater) & pelindung tebing pantai; penetapan sempadan pantai berbasis proyeksi abrasi."
        )
        export_rows.append(
            {
                "ID Wilayah": r["id_kabupaten"],
                "Kabupaten/Kota": r["nama_kabupaten_kota"],
                "Zona Pesisir": r["zona_pesisir"],
                "Panjang Garis Pantai (km)": r["panjang_garis_pantai_km"],
                "Elevasi Rata-rata (m)": r["elevasi_rata_rata_m"],
                "Laju Penurunan Tanah (cm/thn)": round(r["subsidence_cm_thn"], 2),
                "Kerusakan Aktual 2025 (ha/bln)": r["kerusakan_2025_ha"],
                f"Proyeksi {horizon} Bulan (ha/bln)": r["proyeksi_ha"],
                "Status Kerentanan": r["status_kerentanan"],
                "Kategori Prioritas KKP": prioritas,
                "Rekomendasi Intervensi Teknis": rekomendasi,
            }
        )
    return pd.DataFrame(export_rows)


def build_policy_brief_text(export_df: pd.DataFrame, horizon: int) -> str:
    """Membuat ringkasan kebijakan teks sederhana untuk laporan cepat petugas KKP."""
    lines = [
        "RINGKASAN KEBIJAKAN MITIGASI BENCANA PESISIR JAWA BARAT (KKP)",
        f"Horizon Proyeksi: {horizon} Bulan ({format_horizon_years(horizon)})",
        "=" * 72,
        "",
        "1. PRIORITAS 1 (HOTSPOT PANTURA): Kab. Indramayu, Kab. Bekasi, Kab. Karawang",
        "   Karakteristik: Penurunan muka tanah (land subsidence) + banjir rob berulang pada pantai landai.",
        "   Intervensi: Seawall/revetment di titik kritis, rehabilitasi mangrove greenbelt, pengendalian air tanah.",
        "",
        "2. PRIORITAS 2 (HOTSPOT PANSELA): Kab. Sukabumi, Kab. Garut, Kab. Pangandaran",
        "   Karakteristik: Gelombang energi tinggi Samudra Hindia & abrasi tebing pantai terbuka.",
        "   Intervensi: Breakwater lepas pantai, pelindung tebing, penetapan sempadan pantai.",
        "",
        "3. RINGKASAN PROYEKSI 11 KABUPATEN/KOTA:",
    ]
    proj_col = f"Proyeksi {horizon} Bulan (ha/bln)"
    for _, row in export_df.iterrows():
        lines.append(
            f"   - {row['Kabupaten/Kota']} ({row['Zona Pesisir']}): "
            f"Proyeksi {row[proj_col]:.1f} ha/bln [{row['Status Kerentanan']}] | {row['Kategori Prioritas KKP']}"
        )
    return "\n".join(lines)


def render_modul_mitigasi(data: dict, forecasts_df: pd.DataFrame, selected_id: str, horizon: int) -> None:
    """Merender Modul 4 sesuai Wireframe Gambar 3.10 & Black Box BB-06."""
    st.subheader("Modul 4: Rekomendasi Prioritas Mitigasi Infrastruktur")

    status_df = build_regency_status_table(
        data, forecasts_df, horizon, basis=f"Proyeksi Horizon Terpilih ({horizon} Bulan)"
    )
    sel = status_df[status_df["id_kabupaten"] == selected_id].iloc[0]
    sel_color = VULN_COLORS[sel["status_kerentanan"]]
    is_pantura = sel["zona_pesisir"] == "Pantura"

    aksi_spesifik = (
        "Fokus pada peninggian tanggul laut (<i>seawall</i>), penanaman sabuk hijau <i>mangrove</i> di kawasan tambak, "
        "dan pembatasan pengambilan air tanah dalam."
        if is_pantura
        else "Fokus pada pemasangan pemecah gelombang (<i>breakwater</i>), penguatan pelindung tebing pantai, dan "
        "penegakan zona sempadan pantai aman gelombang tinggi."
    )
    st.markdown(
        f"""
        <div class="priority-card priority-selected">
            <b>Fokus Wilayah Terpilih: {sel['nama_kabupaten_kota']} ({sel['zona_pesisir']})</b>
            &nbsp;<span class="risk-pill" style="background:{sel_color};">{sel['status_kerentanan']}</span><br>
            <span style="color:#334155; font-size:0.92rem;">
                Proyeksi rata-rata {horizon} bulan ({format_horizon_years(horizon)}): <b>{sel['proyeksi_ha']:.1f} ha/bln</b>
                (Aktual 2025: {sel['kerusakan_2025_ha']:.1f} ha/bln • Penurunan tanah: {sel['subsidence_cm_thn']:.2f} cm/thn).<br>
                <b>Langkah Utama Petugas KKP:</b> {aksi_spesifik}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prioritas 1 & 2 sesuai Wireframe 3.10
    st.markdown(
        """
        <div class="priority-card priority-p1">
            <h4 style="margin:0 0 6px 0; color:#991B1B;">
                PRIORITAS 1 (HOTSPOT PANTURA): Kab. Indramayu, Kab. Bekasi, Kab. Karawang
            </h4>
            <p style="margin:0 0 8px 0; color:#334155;">
                <b>Karakteristik:</b> Bencana geologi (<i>land subsidence</i>) + banjir rob berulang pada pantai landai.
            </p>
            <b>Rekomendasi Teknis:</b>
            <ol style="margin-top:4px; margin-bottom:0; color:#1E293B;">
                <li>Pembangunan/peninggian tanggul laut (<i>seawall</i>) dan <i>revetment</i> di segmen kritis.</li>
                <li>Rehabilitasi sabuk hijau <i>mangrove</i> (<i>mangrove greenbelt</i>) untuk meredam gelombang.</li>
                <li>Pengendalian ekstraksi air tanah di zona pesisir padat.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="priority-card priority-p2">
            <h4 style="margin:0 0 6px 0; color:#92400E;">
                PRIORITAS 2 (HOTSPOT PANSELA): Kab. Sukabumi, Kab. Garut, Kab. Pangandaran
            </h4>
            <p style="margin:0 0 8px 0; color:#334155;">
                <b>Karakteristik:</b> Energi gelombang tinggi Samudra Hindia &amp; abrasi tebing pantai terbuka.
            </p>
            <b>Rekomendasi Teknis:</b>
            <ol style="margin-top:4px; margin-bottom:0; color:#1E293B;">
                <li>Pemasangan pemecah gelombang (<i>breakwater</i>) dan pelindung tebing pantai.</li>
                <li>Penetapan sempadan pantai berbasis proyeksi kemunduran garis pantai.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Ekspor Laporan Rekomendasi (CSV / Ringkasan Kebijakan KKP) sesuai Wireframe 3.10 & BB-06
    export_df = build_mitigation_export_df(status_df, horizon)
    policy_txt = build_policy_brief_text(export_df, horizon)

    st.markdown("#### Ekspor Laporan Rekomendasi (CSV / Ringkasan Kebijakan KKP)")
    dl1, dl2 = st.columns([1, 1])
    with dl1:
        st.download_button(
            label="📥 Unduh Ringkasan Mitigasi (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"rekomendasi_mitigasi_pesisir_jabar_{horizon}bln.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="📄 Unduh Ringkasan Kebijakan KKP (TXT)",
            data=policy_txt.encode("utf-8"),
            file_name=f"ringkasan_kebijakan_kkp_{horizon}bln.txt",
            mime="text/plain",
            width="stretch",
        )

    with st.expander("📋 Pratinjau Matriks Rekomendasi 11 Kabupaten/Kota"):
        st.dataframe(export_df, width="stretch", hide_index=True)


# ==============================================================================
# TITIK MASUK UTAMA APLIKASI
# ==============================================================================
def main() -> None:
    inject_custom_css()
    data = load_static_data()
    forecasts_df = compute_all_forecasts_36m()

    modul, selected_id, horizon = render_sidebar(data["coords"])

    if modul.startswith("1."):
        render_modul_proyeksi(data, forecasts_df, selected_id, horizon)
    elif modul.startswith("2."):
        render_modul_peta(data, forecasts_df, selected_id, horizon)
    elif modul.startswith("3."):
        render_modul_feature_importance(data, selected_id)
    else:
        render_modul_mitigasi(data, forecasts_df, selected_id, horizon)


if __name__ == "__main__":
    main()

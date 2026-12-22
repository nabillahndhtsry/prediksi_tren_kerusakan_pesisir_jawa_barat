"""
Dashboard Pantau & Perkiraan Kerusakan Pesisir Jawa Barat (Streamlit)
Alat bantu visualisasi perbandingan metode ARIMA, Random Forest, dan LSTM
untuk memperkirakan luas kerusakan pantai akibat abrasi dan banjir rob.
Dirancang terbuka tanpa login dengan bahasa sehari-hari agar mudah dipahami
oleh masyarakat umum maupun petugas Kementerian Kelautan dan Perikanan (KKP).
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

# ==============================================================================
# KONFIGURASI HALAMAN & KAMUS BAHASA AWAM
# ==============================================================================
st.set_page_config(
    page_title="Pantau Kerusakan Pesisir Jawa Barat",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALL_REGENCIES_ID = "ALL"
FORECAST_START_YEAR = 2026
FORECAST_END_YEAR = 2030
FORECAST_HORIZON_MAX = (FORECAST_END_YEAR - FORECAST_START_YEAR + 1) * 12  # 60 bulan (2026–2030)

BULAN_INDO = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

VULN_LEVELS = ["Ekstrem", "Tinggi", "Sedang", "Rendah"]
VULN_COLORS = {
    "Ekstrem": "#DC2626",
    "Tinggi": "#EA580C",
    "Sedang": "#D97706",
    "Rendah": "#16A34A",
}
VULN_PUBLIC_LABELS = {
    "Ekstrem": "Sangat Tinggi",
    "Tinggi": "Tinggi",
    "Sedang": "Sedang",
    "Rendah": "Rendah (Relatif Aman)",
}
VULN_DESC = {
    "Ekstrem": "Sangat Tinggi (> 250 ha/bln)",
    "Tinggi": "Tinggi (131–250 ha/bln)",
    "Sedang": "Sedang (61–130 ha/bln)",
    "Rendah": "Rendah (≤ 60 ha/bln)",
}

MODEL_ORDER = ["LSTM", "Random Forest", "ARIMA"]
MODEL_LABELS_PUBLIC = {
    "LSTM": "LSTM (AI Pengingat Pola 12 Bulan)",
    "Random Forest": "Random Forest (Gabungan Faktor Alam)",
    "ARIMA": "ARIMA (Pola Tren Statistik)",
}
MODEL_SHORT_DESC = {
    "LSTM": "Metode kecerdasan buatan yang mempelajari pola berulang selama 12 bulan terakhir.",
    "Random Forest": "Metode gabungan ratusan pohon keputusan dari kondisi laut, cuaca, tanah, dan tanggul.",
    "ARIMA": "Metode perhitungan statistik berdasarkan pola kenaikan atau penurunan data masa lalu.",
}

FEATURE_META = {
    "target_roll_mean_3": {
        "label": "Rata-rata Kerusakan 3 Bulan Sebelumnya",
        "kategori": "Riwayat Kerusakan Sebelumnya",
        "arti": "Kebiasaan besarnya kerusakan selama 3 bulan berturut-turut sebelumnya yang cenderung berlanjut.",
    },
    "laju_penurunan_tanah_cm_thn": {
        "label": "Kecepatan Tanah Ambles / Turun",
        "kategori": "Kondisi Tanah & Daratan",
        "arti": "Seberapa cepat permukaan tanah pantai turun tiap tahun sehingga air laut makin mudah masuk ke darat.",
    },
    "elevasi_rata_rata_m": {
        "label": "Ketinggian Daratan dari Permukaan Laut",
        "kategori": "Kondisi Tanah & Daratan",
        "arti": "Tinggi rendahnya daratan pantai; daratan yang rendah atau landai jauh lebih mudah terendam banjir pasang.",
    },
    "panjang_tanggul_pengaman_km": {
        "label": "Panjang Tanggul Penahan Ombak",
        "kategori": "Bangunan Pelindung Pantai",
        "arti": "Panjang tembok atau tanggul pantai yang sudah dibangun untuk menahan ombak dan luapan pasang.",
    },
    "tinggi_gelombang_m": {
        "label": "Tinggi Ombak / Gelombang Laut",
        "kategori": "Kondisi Laut",
        "arti": "Besar kecilnya ombak laut yang mengikis garis pantai dan tebing pesisir (abrasi).",
    },
    "tinggi_pasang_maks_m": {
        "label": "Ketinggian Air Pasang Tertinggi",
        "kategori": "Kondisi Laut",
        "arti": "Puncak naiknya air laut setiap bulan yang dapat meluap menjadi banjir rob ke permukiman dan tambak.",
    },
    "curah_hujan_bulanan_mm": {
        "label": "Curah Hujan Bulanan",
        "kategori": "Cuaca & Musim",
        "arti": "Banyaknya hujan dalam sebulan yang memperparah genangan saat berbarengan dengan air laut pasang.",
    },
    "target_lag_2": {
        "label": "Luas Kerusakan 2 Bulan Lalu",
        "kategori": "Riwayat Kerusakan Sebelumnya",
        "arti": "Dampak lanjutan kondisi kerusakan pesisir dari dua bulan sebelumnya.",
    },
    "target_lag_1": {
        "label": "Luas Kerusakan 1 Bulan Lalu",
        "kategori": "Riwayat Kerusakan Sebelumnya",
        "arti": "Kondisi kerusakan bulan lalu yang memengaruhi kerawanan bulan ini.",
    },
    "suhu_permukaan_laut_c": {
        "label": "Suhu Air Laut",
        "kategori": "Kondisi Laut",
        "arti": "Perubahan suhu permukaan laut yang ikut memengaruhi arah angin musim dan cuaca pesisir.",
    },
    "panjang_garis_pantai_km": {
        "label": "Panjang Garis Pantai Daerah",
        "kategori": "Ukuran Wilayah",
        "arti": "Total panjang bibir pantai di suatu kabupaten/kota yang berhadapan langsung dengan laut.",
    },
    "kecepatan_angin_knot": {
        "label": "Kecepatan Angin Laut",
        "kategori": "Cuaca & Musim",
        "arti": "Tiupan angin di atas laut yang mendorong ombak lebih tinggi dan memperluas limpasan pasang.",
    },
}


# ==============================================================================
# FUNGSI BANTU FORMAT & KATEGORI AWAM
# ==============================================================================
def classify_vulnerability(luas_ha: float) -> str:
    """Mengelompokkan luas kerusakan bulanan per wilayah (ha) ke 4 tingkat bahaya."""
    if luas_ha > 250.0:
        return "Ekstrem"
    if luas_ha > 130.0:
        return "Tinggi"
    if luas_ha > 60.0:
        return "Sedang"
    return "Rendah"


def classify_mape_public(mape_pct: float) -> str:
    """Menerjemahkan persentase kesalahan (MAPE) menjadi bahasa mudah dipahami."""
    if mape_pct < 10.0:
        return "Sangat Tepat (Kesalahan < 10%)"
    if mape_pct <= 20.0:
        return "Baik & Andal (Kesalahan 10%–20%)"
    if mape_pct <= 50.0:
        return "Cukup Layak (Kesalahan 20%–50%)"
    return "Kurang Tepat (Kesalahan > 50%)"


def format_short_regency(nama_resmi: str) -> str:
    """Menyingkat 'Kabupaten X' menjadi 'Kab. X' agar ringkas di layar."""
    return nama_resmi.replace("Kabupaten ", "Kab. ")


def format_zone_public(zona: str) -> str:
    """Memberikan keterangan jelas untuk koridor pantai utara dan selatan."""
    if zona == "Pantura":
        return "Pantai Utara (Pantura)"
    if zona == "Pansela":
        return "Pantai Selatan (Pansela)"
    return zona


def format_periode_indo(periode_str: str) -> str:
    """Mengubah '2026-07' menjadi 'Juli 2026'."""
    parts = str(periode_str).split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return f"{BULAN_INDO.get(int(parts[1]), parts[1])} {parts[0]}"
    return str(periode_str)


def format_horizon_years(horizon_months: int) -> str:
    """Memformat label rentang tahun perkiraan dari Januari 2026."""
    end_year = FORECAST_START_YEAR + (horizon_months - 1) // 12
    end_month = ((horizon_months - 1) % 12) + 1
    if horizon_months % 12 == 0:
        if end_year == FORECAST_START_YEAR:
            return f"Jan–Des {FORECAST_START_YEAR}"
        return f"{FORECAST_START_YEAR}–{end_year}"
    return f"Jan {FORECAST_START_YEAR} s.d. {BULAN_INDO[end_month]} {end_year}"


def build_feature_label(fitur_name: str) -> tuple[str, str, str]:
    """Mengembalikan nama faktor berbahasa awam, kelompok, dan penjelasannya."""
    meta = FEATURE_META.get(fitur_name)
    if meta:
        return meta["label"], meta["kategori"], meta["arti"]
    if fitur_name.startswith("kab_"):
        return f"Ciri Khusus Wilayah {fitur_name.replace('kab_', '')}", "Kondisi Daerah", "Perbedaan bawaan antar kabupaten/kota."
    if fitur_name in ("bulan_sin", "bulan_cos"):
        return "Pengaruh Pergantian Musim Bulanan", "Cuaca & Musim", "Pola musiman hujan dan angin sepanjang tahun."
    if fitur_name == "zona_pantura":
        return "Posisi Pantai Utara vs Selatan", "Kondisi Daerah", "Perbedaan karakter laut antara Pantura dan Pansela."
    return fitur_name, "Lainnya", "Faktor pendukung perkiraan."


def inject_custom_css() -> None:
    """Menambahkan tata letak bersih dan nyaman dibaca di desktop maupun ponsel."""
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
            min-height: 112px;
        }
        .kpi-title {
            font-size: 0.84rem;
            color: #475569;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.5rem;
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
            font-size: 0.93rem;
        }
        .target-box {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 6px solid #0D9488;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 14px;
            color: #0F172A;
            font-size: 0.95rem;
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
    """Menampilkan satu kartu angka ringkas yang mudah dibaca."""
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
# PEMUATAN DATA & MODEL DENGAN CACHING
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_static_data() -> dict:
    """Memuat seluruh dataset, hasil pengujian model, dan koordinat 11 wilayah."""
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
    """Menyiapkan konteks data latih 75% (2018–2023) bila perlu membangun ulang model lintas versi."""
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


def _load_lstm_portable() -> "tf.keras.Model":
    """Memuat model LSTM dengan fallback bobot NumPy portabel bila versi Keras berbeda."""
    import tensorflow as tf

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


@st.cache_resource(show_spinner="Menyiapkan model perkiraan pantai...")
def load_trained_artifacts() -> dict:
    """Memuat seluruh artefak terlatih dengan fallback otomatis lintas versi."""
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


@st.cache_data(show_spinner="Menghitung perkiraan kerusakan pesisir 2026–2030...")
def compute_all_forecasts_60m() -> pd.DataFrame:
    """
    Menghitung perkiraan 60 bulan ke depan (Januari 2026 s.d. Desember 2030)
    untuk seluruh 11 kabupaten/kota memakai ARIMA, Random Forest (26 fitur), dan LSTM (lookback 12).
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
    horizon = FORECAST_HORIZON_MAX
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

        # 1. ARIMA: perbarui state menggunakan data 2024-2025 tanpa melatih ulang parameter
        fitted = arima_models[id_kab]["fitted_model"]
        updated_arima = fitted.append(y_test, refit=False)
        arima_forecasts[id_kab] = np.maximum(0.0, updated_arima.forecast(steps=horizon).astype(float))

        # 2. Susun fitur kondisi alam masa depan dari rata-rata musiman tiap bulan (2018-2025)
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
            year = FORECAST_START_YEAR + (step - 1) // 12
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

        # Jendela awal LSTM (sesuai lookback di scaler, default 12 bulan terakhir tahun 2025)
        g_tail = g.tail(lookback).copy()
        g_tail["bulan_sin"] = np.sin(2.0 * np.pi * g_tail["bulan"].astype(float) / 12.0)
        g_tail["bulan_cos"] = np.cos(2.0 * np.pi * g_tail["bulan"].astype(float) / 12.0)
        g_tail["zona_pantura"] = zona_pantura
        for col_name, val in zip(ohe_cols, ohe_vec):
            g_tail[col_name] = float(val)
        tail_x_s = feature_scaler.transform(g_tail[exog_cols].to_numpy(dtype=float))
        tail_y_s = target_scaler.transform(g_tail[[TARGET_COL]].to_numpy(dtype=float)).ravel()
        seq_batch.append(np.column_stack([tail_x_s, tail_y_s]))

        rf_histories[id_kab] = g[TARGET_COL].tail(3).tolist()

    # 3. Perkiraan berurutan LSTM untuk 11 wilayah sekaligus (60 langkah)
    seq_tensor = np.asarray(seq_batch, dtype=np.float32)
    lstm_preds = np.zeros((len(regencies), horizon), dtype=float)
    for step in range(horizon):
        y_hat_s = lstm_model(seq_tensor, training=False).numpy().reshape(-1, 1)
        y_hat_ha = np.maximum(0.0, target_scaler.inverse_transform(y_hat_s).ravel())
        lstm_preds[:, step] = y_hat_ha
        next_exog = np.asarray([future_exog_scaled[k][step] for k in regencies], dtype=np.float32)
        next_row = np.column_stack([next_exog, y_hat_s.ravel()]).astype(np.float32)
        seq_tensor = np.concatenate([seq_tensor[:, 1:, :], next_row[:, None, :]], axis=1)

    # 4. Perkiraan berurutan Random Forest (26 fitur) untuk 11 wilayah sekaligus (60 langkah)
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
# NAVIGASI BILAH SISI (SIDEBAR)
# ==============================================================================
def render_sidebar(coords_df: pd.DataFrame, metrics_summary: dict) -> tuple[str, str, int, int, int]:
    """Menampilkan kontrol wilayah (default: Semua Kab/Kota), bulan & tahun perkiraan, serta menu."""
    lookback_val = int(metrics_summary["adaptive_temporal_params"]["lookback_lstm"])
    n_rf_fitur = len(metrics_summary["model_details"]["random_forest"].get("top_10_feature_importance", []))
    n_rf_total = int(metrics_summary["model_details"]["random_forest"].get("n_features", max(26, n_rf_fitur)))

    with st.sidebar:
        st.markdown("## 🌊 Pantau Pesisir\n**Provinsi Jawa Barat**")
        st.caption("Perkiraan kerusakan pantai akibat ombak (abrasi) & air pasang (banjir rob) untuk warga dan petugas KKP.")
        st.divider()

        modul = st.radio(
            "Pilih Halaman",
            options=[
                "1. Perkiraan Kerusakan Pantai",
                "2. Peta Daerah Rawan",
                "3. Penyebab Utama Kerusakan",
                "4. Saran Penanganan & Pencegahan",
            ],
            index=0,
            label_visibility="collapsed",
        )
        st.divider()

        # Pilihan Wilayah dengan default KESELURUHAN Kab/Kota
        options_df = coords_df.sort_values("id_kabupaten").reset_index(drop=True)
        option_ids = [ALL_REGENCIES_ID] + options_df["id_kabupaten"].tolist()
        label_map = {ALL_REGENCIES_ID: "Semua Kab/Kota (11 Wilayah Jawa Barat)"}
        for _, row in options_df.iterrows():
            label_map[row["id_kabupaten"]] = f"{format_short_regency(row['nama_kabupaten_kota'])} ({row['zona_pesisir']})"

        selected_id = st.selectbox(
            "Pilih Daerah (Kabupaten/Kota)",
            options=option_ids,
            index=0,
            format_func=lambda k: label_map[k],
            help="Default menampilkan gabungan keseluruhan 11 daerah pantai di Jawa Barat. Pilih salah satu daerah untuk melihat rinciannya.",
        )

        # Pilihan Bulan dan Tahun Prediksi
        st.markdown("**Waktu Perkiraan yang Ingin Dilihat**")
        col_bln, col_thn = st.columns(2)
        with col_bln:
            pred_month = st.selectbox(
                "Bulan",
                options=list(range(1, 13)),
                index=0,
                format_func=lambda m: BULAN_INDO[m],
                help="Pilih bulan target perkiraan (Januari sampai Desember).",
            )
        with col_thn:
            pred_year = st.selectbox(
                "Tahun",
                options=list(range(FORECAST_START_YEAR, FORECAST_END_YEAR + 1)),
                index=1,  # Default 2027
                help="Pilih tahun target perkiraan (2026 sampai 2030).",
            )

        target_step = (pred_year - FORECAST_START_YEAR) * 12 + pred_month
        horizon_slider = st.slider(
            "Rentang Grafik ke Depan (Bulan)",
            min_value=12,
            max_value=FORECAST_HORIZON_MAX,
            value=max(24, min(FORECAST_HORIZON_MAX, ((target_step + 11) // 12) * 12)),
            step=6,
            help="Mengatur seberapa jauh garis perkiraan ditampilkan pada grafik.",
        )
        effective_horizon = max(horizon_slider, target_step)
        st.caption(
            f"Target dipilih: **{BULAN_INDO[pred_month]} {pred_year}** • "
            f"Grafik menampilkan **{effective_horizon} Bulan** ({format_horizon_years(effective_horizon)})"
        )

        st.markdown(
            f"""
            <div class="sidebar-meta">
                <b>Ringkasan Sistem Prediksi</b><br>
                • Catatan Kejadian: 2018–2025 (11 Daerah)<br>
                • Dataset: 1.056 baris (2018–2025)<br>
                  (DIBI BNPB & BPBD Jabar, DKP Jabar, BIG/InaTides, BMKG Maritim, NOAA, dan Badan Geologi)
                • Split Temporal: 75% : 25%<br>
                • Ingatan AI (LSTM): {lookback_val} Bulan Terakhir<br>
                • Faktor Random Forest: {n_rf_total} Faktor<br>
                • Akses Publik: Terbuka (Tanpa Login)
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("ℹ️ Penjelasan Mudah (Untuk Masyarakat)"):
            st.markdown(
                """
                - **Hektar (ha):** Ukuran luas wilayah terdampak. Sebagai gambaran, **1 hektar ≈ seluas 1,4 lapangan sepak bola**.
                - **Abrasi:** Pengikisan daratan atau pantai sedikit demi sedikit akibat hantaman ombak.
                - **Banjir Rob:** Luapan air laut pasang yang masuk menggenangi jalan, rumah, atau tambak di pesisir.
                - **Cara Pakai:** Pilih daerah di atas (atau biarkan *Semua Kab/Kota*), pilih **Bulan** dan **Tahun**, lalu lihat perkiraan luas kerusakannya.
                """
            )

    return modul, selected_id, pred_month, pred_year, effective_horizon


# ==============================================================================
# MODUL 1: PERKIRAAN LUAS KERUSAKAN PANTAI
# ==============================================================================
def get_best_model_row(metrics_df: pd.DataFrame) -> pd.Series:
    """Mengambil metode dengan rata-rata selisih (RMSE) paling kecil."""
    return metrics_df.sort_values("rmse", ascending=True).iloc[0]


def render_modul_proyeksi(
    data: dict,
    forecasts_df: pd.DataFrame,
    selected_id: str,
    pred_month: int,
    pred_year: int,
    horizon: int,
) -> None:
    """Merender Modul 1 dengan pilihan keseluruhan Kab/Kota maupun per daerah + bulan/tahun target."""
    st.subheader("1. Perkiraan Luas Kerusakan Pantai Akibat Abrasi & Banjir Rob")

    df_monthly = data["monthly"]
    df_annual = data["annual"]
    df_test_pred = data["test_pred"]
    df_overall = data["overall_metrics"]
    df_per_kab = data["per_kab_metrics"]
    coords_df = data["coords"]
    lookback_val = int(data["metrics_summary"]["adaptive_temporal_params"]["lookback_lstm"])
    arima_orders = {
        item["id_kabupaten"]: item for item in data["metrics_summary"]["model_details"]["arima_orders"]
    }

    target_periode = f"{pred_year}-{pred_month:02d}"
    target_label_indo = f"{BULAN_INDO[pred_month]} {pred_year}"
    is_all = selected_id == ALL_REGENCIES_ID
    best_global = get_best_model_row(df_overall)

    if is_all:
        nama_resmi = "Keseluruhan 11 Kab/Kota Pesisir Jawa Barat"
        reg_hist = (
            df_monthly.groupby(["periode", "tahun", "bulan"], as_index=False)["total_luas_kerusakan_hektar"]
            .sum()
            .sort_values(["tahun", "bulan"])
        )
        reg_test = (
            df_test_pred.groupby("periode", as_index=False)[["y_actual", "pred_arima", "pred_rf", "pred_lstm"]]
            .sum()
            .sort_values("periode")
        )
        reg_fc = (
            forecasts_df[forecasts_df["step"] <= horizon]
            .groupby(["step", "periode", "tahun", "bulan"], as_index=False)[["pred_arima", "pred_rf", "pred_lstm"]]
            .sum()
            .sort_values("step")
        )

        latest_avg_2025 = float(reg_hist[reg_hist["tahun"] == 2025]["total_luas_kerusakan_hektar"].mean())
        avg_per_kab_2025 = latest_avg_2025 / len(coords_df)
        latest_risk = classify_vulnerability(avg_per_kab_2025)
        risk_color = VULN_COLORS[latest_risk]
        coast_km = float(df_monthly.groupby("id_kabupaten")["panjang_garis_pantai_km"].last().sum())

        st.markdown(
            f"""
            <div class="info-banner">
                <b>Wilayah Aktif:</b> {nama_resmi} (Pantai Utara &amp; Pantai Selatan • Total Panjang Pantai <b>{coast_km:.1f} km</b>)<br>
                Rata-rata Total Kerusakan Tahun 2025: <b>{latest_avg_2025:,.1f} ha/bulan</b>
                (rata-rata <b>{avg_per_kab_2025:.1f} ha/bulan</b> per kabupaten/kota)
                &nbsp;<span class="risk-pill" style="background:{risk_color};">Tingkat Rawan Rata-rata: {VULN_PUBLIC_LABELS[latest_risk]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        active_metrics = df_overall.copy()
        active_best = best_global
        metric_scope = "global"
    else:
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
                <b>Wilayah Aktif:</b> {nama_resmi} ({format_zone_public(zona)} • Panjang Pantai <b>{coast_km:.1f} km</b> •
                Rata-rata Kerusakan 2025: <b>{latest_avg_2025:.1f} ha/bulan</b>)
                &nbsp;<span class="risk-pill" style="background:{risk_color};">Tingkat Rawan: {VULN_PUBLIC_LABELS[latest_risk]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        scope_col, _ = st.columns([1.5, 1.0])
        with scope_col:
            metric_choice = st.radio(
                "Tampilan Penilaian Ketepatan",
                options=[
                    f"Khusus {format_short_regency(nama_resmi)} (24 bulan uji)",
                    "Keseluruhan 11 Kab/Kota Jawa Barat (264 data uji)",
                ],
                horizontal=True,
            )
        reg_metrics = df_per_kab[df_per_kab["id_kabupaten"] == selected_id].copy()
        if metric_choice.startswith("Khusus"):
            active_metrics = reg_metrics
            active_best = get_best_model_row(reg_metrics)
            metric_scope = "region"
        else:
            active_metrics = df_overall.copy()
            active_best = best_global
            metric_scope = "global"

    # Sorotan hasil tepat pada Bulan & Tahun Prediksi yang dipilih pengguna
    target_row = reg_fc[reg_fc["periode"] == target_periode].iloc[0]
    best_model_name = str(active_best["model"])
    best_col_map = {"LSTM": "pred_lstm", "Random Forest": "pred_rf", "ARIMA": "pred_arima"}
    target_val = float(target_row[best_col_map[best_model_name]])
    target_delta_pct = ((target_val - latest_avg_2025) / max(latest_avg_2025, 1e-6)) * 100.0
    arah_target = "naik" if target_delta_pct > 2.0 else ("turun" if target_delta_pct < -2.0 else "hampir sama")

    if is_all:
        per_kab_target = forecasts_df[forecasts_df["periode"] == target_periode].copy()
        best_global_col = best_col_map[str(best_global["model"])]
        high_cnt = int((per_kab_target[best_global_col] > 130.0).sum())
        target_status = classify_vulnerability(target_val / len(coords_df))
        extra_note = (
            f" (rata-rata <b>{target_val / len(coords_df):.1f} ha</b> per daerah • "
            f"<b>{high_cnt} dari 11 daerah</b> masuk kategori Tinggi/Sangat Tinggi)"
        )
    else:
        target_status = classify_vulnerability(target_val)
        extra_note = ""

    st.markdown(
        f"""
        <div class="target-box">
            <b>📅 Perkiraan Bulan Terpilih — {target_label_indo} ({nama_resmi}):</b><br>
            Menurut metode paling tepat (<b>{best_model_name}</b>), perkiraan luas kerusakan pantai pada
            <b>{target_label_indo}</b> adalah <b>{target_val:,.1f} hektar</b>{extra_note} —
            <i>{arah_target} {target_delta_pct:+.1f}%</i> dibanding rata-rata tahun 2025, dengan tingkat rawan
            <b>{VULN_PUBLIC_LABELS[target_status]}</b>.<br>
            <span style="font-size:0.86rem; color:#334155;">
                Perbandingan 3 metode untuk {target_label_indo}:
                <b>LSTM:</b> {float(target_row['pred_lstm']):,.1f} ha &nbsp;|&nbsp;
                <b>Random Forest:</b> {float(target_row['pred_rf']):,.1f} ha &nbsp;|&nbsp;
                <b>ARIMA:</b> {float(target_row['pred_arima']):,.1f} ha
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Kartu Angka Mudah Dipahami
    ketepatan_pct = max(0.0, 100.0 - float(active_best["mape_pct"]))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Metode Paling Tepat",
            best_model_name,
            MODEL_SHORT_DESC[best_model_name],
            accent="#0F4C81",
        )
    with c2:
        render_kpi_card(
            "Rata-rata Meleset (RMSE)",
            f"± {active_best['rmse']:.1f} ha",
            f"Selisih rata-rata per bulan dari kejadian nyata (nilai terkecil: {active_best['mae']:.1f} ha).",
            accent="#0D9488",
        )
    with c3:
        render_kpi_card(
            "Tingkat Ketepatan (MAPE)",
            f"{ketepatan_pct:.1f} %",
            f"{classify_mape_public(float(active_best['mape_pct']))}.",
            accent="#2563EB",
        )
    with c4:
        if is_all:
            r2_val = float(active_best["r2"])
            if r2_val >= 0:
                r2_display = f"{r2_val * 100:.1f} %"
                r2_desc = f"Kecocokan garis perkiraan terhadap naik-turun kejadian nyata (skor R² = {r2_val:.2f})."
            else:
                r2_display = f"{best_global['r2'] * 100:.1f} % (Jabar)"
                r2_desc = (
                    f"Pola gabungan 11 daerah sangat cocok (R² = {best_global['r2']:.2f}); "
                    f"fluktuasi musiman 1 daerah lebih acak (skor lokal {r2_val:.2f})."
                )
            render_kpi_card(
                "Kecocokan Pola Kejadian (R²)",
                r2_display,
                r2_desc,
                accent="#4F46E5",
            )
        else:
            render_kpi_card(
                "Selisih Absolut (MAE)",
                f"{active_best['mae']:.1f} ha",
                "Rata-rata selisih absolut antara perkiraan dan kejadian nyata per bulan.",
                accent="#4F46E5",
            )

    st.markdown("")
    chart_window = st.radio(
        "Rentang Waktu yang Ditampilkan di Grafik",
        options=["Mulai Pengujian & Perkiraan (2024 ke depan)", "Semua Catatan Sejarah (2018 ke depan)"],
        index=1,
        horizontal=True,
    )

    # Grafik Interaktif Aktual vs 3 Metode
    fig = go.Figure()
    hist_plot = reg_hist if chart_window.startswith("Semua") else reg_hist[reg_hist["tahun"] >= 2024]
    fig.add_trace(
        go.Scatter(
            x=hist_plot["periode"],
            y=hist_plot["total_luas_kerusakan_hektar"],
            mode="lines",
            name="Kejadian Nyata (2018–2025)",
            line=dict(color="#0F172A", width=2.8),
            hovertemplate="<b>%{x}</b><br>Kejadian Nyata: %{y:,.1f} ha<extra></extra>",
        )
    )

    comb_periods = pd.concat([reg_test["periode"], reg_fc["periode"]], ignore_index=True)
    comb_lstm = pd.concat([reg_test["pred_lstm"], reg_fc["pred_lstm"]], ignore_index=True)
    comb_rf = pd.concat([reg_test["pred_rf"], reg_fc["pred_rf"]], ignore_index=True)
    comb_arima = pd.concat([reg_test["pred_arima"], reg_fc["pred_arima"]], ignore_index=True)

    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_lstm,
            mode="lines",
            name=f"Perkiraan LSTM (Ingatan {lookback_val} Bln)",
            line=dict(color="#0D9488", width=2.4, dash="dash"),
            hovertemplate="<b>%{x}</b><br>LSTM: %{y:,.1f} ha<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_rf,
            mode="lines",
            name="Perkiraan Random Forest",
            line=dict(color="#D97706", width=2.2, dash="dashdot"),
            hovertemplate="<b>%{x}</b><br>Random Forest: %{y:,.1f} ha<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=comb_periods,
            y=comb_arima,
            mode="lines",
            name="Perkiraan ARIMA",
            line=dict(color="#6366F1", width=2.0, dash="dot"),
            hovertemplate="<b>%{x}</b><br>ARIMA: %{y:,.1f} ha<extra></extra>",
        )
    )

    # Titik sorotan tepat pada Bulan & Tahun Prediksi yang dipilih pengguna
    fig.add_trace(
        go.Scatter(
            x=[target_periode],
            y=[target_val],
            mode="markers+text",
            name=f"Pilihan Anda ({target_label_indo})",
            marker=dict(size=13, color="#DC2626", symbol="star", line=dict(width=1.5, color="#FFFFFF")),
            text=[f"{target_val:,.0f} ha"],
            textposition="top center",
            textfont=dict(size=11, color="#DC2626"),
            hovertemplate=f"<b>Pilihan: {target_label_indo}</b><br>Perkiraan ({best_model_name}): %{{y:,.1f}} ha<extra></extra>",
        )
    )

    if len(reg_fc) > 0:
        first_fc_period = str(reg_fc["periode"].iloc[0])
        last_fc_period = str(reg_fc["periode"].iloc[-1])
        fig.add_vrect(
            x0=first_fc_period,
            x1=last_fc_period,
            fillcolor="#E0F2FE",
            opacity=0.32,
            layer="below",
            line_width=0,
            annotation_text=f"Area Perkiraan Masa Depan ({horizon} Bln)",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#0369A1"),
        )
    fig.add_vline(x=target_periode, line_width=1.5, line_dash="dot", line_color="#DC2626")

    if chart_window.startswith("Semua"):
        fig.add_vline(x="2024-01", line_width=1.3, line_dash="dash", line_color="#94A3B8")
        fig.add_annotation(
            x="2024-01",
            y=1.04,
            yref="paper",
            text="Mulai Pengujian (Jan 2024)",
            showarrow=False,
            font=dict(size=10.5, color="#475569"),
        )

    fig.update_layout(
        title=dict(
            text=f"Grafik Kejadian Nyata vs Perkiraan Kerusakan — {nama_resmi} ({format_horizon_years(horizon)})",
            font=dict(size=15, color="#0F172A"),
        ),
        xaxis_title="Waktu (Tahun-Bulan)",
        yaxis_title="Luas Kerusakan Pantai (Hektar)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=72, b=20),
        height=430,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    # Jika mode "Semua Kab/Kota" aktif, tampilkan rincian 11 daerah pada bulan & tahun pilihan
    if is_all:
        with st.expander(f"📋 Lihat Rincian Perkiraan {target_label_indo} per Kabupaten/Kota (11 Daerah)", expanded=True):
            detail_bulan = forecasts_df[forecasts_df["periode"] == target_periode].copy()
            best_col = best_col_map[str(best_global["model"])]
            detail_bulan["Tingkat Rawan"] = detail_bulan[best_col].apply(
                lambda v: VULN_PUBLIC_LABELS[classify_vulnerability(float(v))]
            )
            detail_show = (
                detail_bulan[
                    [
                        "nama_kabupaten_kota",
                        "zona_pesisir",
                        "pred_lstm",
                        "pred_rf",
                        "pred_arima",
                        "Tingkat Rawan",
                    ]
                ]
                .sort_values(best_col, ascending=False)
                .rename(
                    columns={
                        "nama_kabupaten_kota": "Kabupaten / Kota",
                        "zona_pesisir": "Wilayah Pantai",
                        "pred_lstm": "Perkiraan LSTM (ha)",
                        "pred_rf": "Perkiraan Random Forest (ha)",
                        "pred_arima": "Perkiraan ARIMA (ha)",
                    }
                )
            )
            st.dataframe(
                detail_show.style.format(
                    {
                        "Perkiraan LSTM (ha)": "{:,.1f}",
                        "Perkiraan Random Forest (ha)": "{:,.1f}",
                        "Perkiraan ARIMA (ha)": "{:,.1f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # Tabel Perbandingan Ketepatan 3 Metode (bahasa ramah awam)
    st.markdown("#### Perbandingan Ketepatan 3 Metode Prediksi (Pengujian Data 2024–2025)")
    display_df = active_metrics.copy()
    display_df["rank"] = display_df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    display_df = display_df.sort_values("rank")
    order_tuple = tuple(arima_orders[selected_id]["order"]) if (not is_all and selected_id in arima_orders) else None
    display_df["Metode Prediksi"] = display_df["model"].apply(
        lambda m: f"ARIMA {order_tuple}" if (m == "ARIMA" and metric_scope == "region" and order_tuple) else MODEL_LABELS_PUBLIC[m]
    )
    display_df["Tingkat Ketepatan (%)"] = 100.0 - display_df["mape_pct"].astype(float)
    display_df["Penilaian Mudah"] = display_df["mape_pct"].apply(classify_mape_public)

    table_columns = ["Metode Prediksi", "rmse", "mae", "mape_pct", "Tingkat Ketepatan (%)"]
    if is_all:
        table_columns.append("r2")
    table_columns.append("Penilaian Mudah")
    table_show = display_df[table_columns].rename(
        columns={
            "rmse": "Rata-rata Meleset (RMSE, ha)",
            "mae": "Selisih Harian/Bulanan (MAE, ha)",
            "mape_pct": "Persen Meleset (MAPE, %)",
            "r2": "Kecocokan Pola (R²)",
        }
    )
    st.dataframe(
        table_show.style.format(
            {
                "Rata-rata Meleset (RMSE, ha)": "{:.2f}",
                "Selisih Harian/Bulanan (MAE, ha)": "{:.2f}",
                "Persen Meleset (MAPE, %)": "{:.2f}",
                "Tingkat Ketepatan (%)": "{:.1f}%",
                "Kecocokan Pola (R²)": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("📈 Lihat Catatan Sejarah Kerusakan Tahunan (Tahun 2010–2025)"):
        if is_all:
            ann_reg = df_annual.groupby("tahun", as_index=False)["total_luas_kerusakan_hektar"].sum().sort_values("tahun")
        else:
            ann_reg = df_annual[df_annual["id_kabupaten"] == selected_id].sort_values("tahun")
        fig_ann = go.Figure()
        fig_ann.add_trace(
            go.Scatter(
                x=ann_reg["tahun"],
                y=ann_reg["total_luas_kerusakan_hektar"],
                mode="lines+markers",
                line=dict(color="#0F4C81", width=2.4),
                marker=dict(size=7),
                name="Total Kerusakan Tahunan (ha)",
            )
        )
        fig_ann.update_layout(
            title=f"Catatan Total Kerusakan Tahunan — {nama_resmi} (2010–2025)",
            xaxis_title="Tahun",
            yaxis_title="Luas Kerusakan (Hektar)",
            height=290,
            margin=dict(l=20, r=20, t=45, b=20),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_ann, width="stretch")

    with st.expander("🔬 Kamus Istilah Teknis (Untuk Peneliti / Sidang Skripsi)"):
        st.markdown(
            f"""
            - **RMSE (Root Mean Squared Error):** Akar rata-rata kuadrat galat prediksi dalam satuan hektar.
            - **MAE (Mean Absolute Error):** Rata-rata selisih absolut antara nilai aktual dan hasil prediksi (hektar).
            - **MAPE (Mean Absolute Percentage Error):** Rata-rata persentase kesalahan relatif terhadap data aktual (Hyndman & Athanasopoulos, 2021).
            - **R² (Koefisien Determinasi):** Proporsi variasi data uji yang berhasil dijelaskan oleh model.
            - **Konfigurasi Aktif Model:** LSTM `lookback = {lookback_val}` bulan (`{data['metrics_summary']['model_details']['lstm']['best_config']['units']}` unit),
              Random Forest `{data['metrics_summary']['model_details']['random_forest'].get('n_features', 26)}` fitur (termasuk `lag_1`, `lag_2`, `roll_mean_3`),
              dan ARIMA(p,d,q) terpilih berbasis nilai AIC terendah per kabupaten/kota.
            """
        )


# ==============================================================================
# MODUL 2: PETA DAERAH RAWAN PESISIR JAWA BARAT
# ==============================================================================
def build_regency_status_table(
    data: dict,
    forecasts_df: pd.DataFrame,
    pred_month: int,
    pred_year: int,
    horizon: int,
    basis_code: str,
) -> pd.DataFrame:
    """Menyusun status kerawanan seluruh 11 kab/kota sesuai basis pilihan peta."""
    df_monthly = data["monthly"]
    df_per_kab = data["per_kab_metrics"]
    coords_df = data["coords"].copy()
    target_periode = f"{pred_year}-{pred_month:02d}"

    rows = []
    for _, c_row in coords_df.iterrows():
        id_kab = c_row["id_kabupaten"]
        hist_kab = df_monthly[df_monthly["id_kabupaten"] == id_kab]
        fc_kab_horizon = forecasts_df[(forecasts_df["id_kabupaten"] == id_kab) & (forecasts_df["step"] <= horizon)]
        fc_kab_target = forecasts_df[(forecasts_df["id_kabupaten"] == id_kab) & (forecasts_df["periode"] == target_periode)]

        best_m = str(get_best_model_row(df_per_kab[df_per_kab["id_kabupaten"] == id_kab])["model"])
        fc_col = {"LSTM": "pred_lstm", "Random Forest": "pred_rf", "ARIMA": "pred_arima"}[best_m]

        avg_2025 = float(hist_kab[hist_kab["tahun"] == 2025]["total_luas_kerusakan_hektar"].mean())
        avg_proj = float(fc_kab_horizon[fc_col].mean())
        val_target = float(fc_kab_target[fc_col].iloc[0])

        if basis_code == "target":
            nilai_utama = val_target
        elif basis_code == "horizon":
            nilai_utama = avg_proj
        else:
            nilai_utama = avg_2025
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
                "target_bulan_ha": round(val_target, 1),
                "proyeksi_ha": round(avg_proj, 1),
                "kerusakan_aktif_ha": round(nilai_utama, 1),
                "status_kerentanan": status,
                "status_awam": VULN_PUBLIC_LABELS[status],
                "model_terbaik": best_m,
            }
        )
    return pd.DataFrame(rows)


def render_modul_peta(
    data: dict,
    forecasts_df: pd.DataFrame,
    selected_id: str,
    pred_month: int,
    pred_year: int,
    horizon: int,
) -> None:
    """Merender peta titik kerawanan 11 daerah pantai utara & selatan Jawa Barat."""
    st.subheader("2. Peta Daerah Rawan Kerusakan Pesisir Jawa Barat")
    target_label = f"{BULAN_INDO[pred_month]} {pred_year}"

    ctrl_col1, ctrl_col2 = st.columns([1.5, 1.0])
    with ctrl_col1:
        basis_peta = st.radio(
            "Data yang Ditampilkan di Peta",
            options=[
                f"Perkiraan Bulan Terpilih ({target_label})",
                f"Rata-rata Perkiraan ({horizon} Bulan ke Depan)",
                "Kejadian Nyata Terakhir (Tahun 2025)",
            ],
            horizontal=True,
        )
    with ctrl_col2:
        mode_peta = st.radio(
            "Jenis Tampilan Peta",
            options=["Peta Wilayah (Online)", "Peta Garis Pantai Sederhana (Offline)"],
            horizontal=True,
        )

    if basis_peta.startswith("Perkiraan Bulan"):
        basis_code = "target"
    elif basis_peta.startswith("Rata-rata"):
        basis_code = "horizon"
    else:
        basis_code = "actual_2025"

    status_df = build_regency_status_table(data, forecasts_df, pred_month, pred_year, horizon, basis_code)

    fig = go.Figure()
    is_geo = mode_peta.startswith("Peta Wilayah")

    for zona_name, line_color in [("Pantura", "#1D4ED8"), ("Pansela", "#0F766E")]:
        z_sub = status_df[status_df["zona_pesisir"] == zona_name].sort_values("lon")
        if is_geo:
            fig.add_trace(
                go.Scattermap(
                    lat=z_sub["lat"],
                    lon=z_sub["lon"],
                    mode="lines",
                    line=dict(width=2, color=line_color),
                    name=format_zone_public(zona_name),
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
                    name=format_zone_public(zona_name),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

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
                sub["status_awam"],
                sub["panjang_garis_pantai_km"],
                sub["karakteristik"],
            ],
            axis=-1,
        )
        hover_tpl = (
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Titik Pantau: %{customdata[2]}<br>"
            "Perkiraan Luas Rusak: <b>%{customdata[3]:.1f} ha/bln</b><br>"
            "Tingkat Rawan: <b>%{customdata[4]}</b><br>"
            "Panjang Pantai: %{customdata[5]:.1f} km<br>"
            "Kondisi Wilayah: %{customdata[6]}<extra></extra>"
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
                    marker=dict(size=sizes, color=VULN_COLORS[level], line=dict(width=1.5, color="#FFFFFF")),
                    text=sub["label_singkat"],
                    textposition="top center",
                    textfont=dict(size=11, color="#0F172A"),
                    name=VULN_DESC[level],
                    customdata=customdata,
                    hovertemplate=hover_tpl,
                )
            )

    # Lingkaran penanda hanya muncul bila pengguna memilih 1 daerah tertentu (bukan ALL)
    if selected_id != ALL_REGENCIES_ID:
        sel_row = status_df[status_df["id_kabupaten"] == selected_id].iloc[0]
        if is_geo:
            fig.add_trace(
                go.Scattermap(
                    lat=[sel_row["lat"]],
                    lon=[sel_row["lon"]],
                    mode="markers",
                    marker=dict(size=32, color="#0F4C81", opacity=0.35),
                    name=f"Pilihan Anda: {sel_row['label_singkat']}",
                    hoverinfo="skip",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=[sel_row["lon"]],
                    y=[sel_row["lat"]],
                    mode="markers",
                    marker=dict(size=32, color="rgba(15,76,129,0.15)", line=dict(width=3, color="#0F4C81")),
                    name=f"Pilihan Anda: {sel_row['label_singkat']}",
                    hoverinfo="skip",
                )
            )

    if is_geo:
        fig.update_layout(
            map=dict(style="open-street-map", center=dict(lat=-6.88, lon=107.65), zoom=7.0),
            height=470,
            margin=dict(l=10, r=10, t=45, b=10),
            title=dict(text=f"Peta Sebaran Daerah Rawan ({basis_peta})", font=dict(size=15)),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
    else:
        fig.update_layout(
            title=dict(text=f"Skema Posisi 11 Daerah Pantai ({basis_peta})", font=dict(size=15)),
            xaxis_title="Garis Bujur Timur",
            yaxis_title="Garis Lintang Selatan",
            xaxis=dict(range=[106.2, 109.0], showgrid=True, gridcolor="#E2E8F0"),
            yaxis=dict(range=[-8.05, -5.75], showgrid=True, gridcolor="#E2E8F0"),
            height=460,
            margin=dict(l=20, r=20, t=45, b=20),
            plot_bgcolor="#F8FAFC",
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Sentuh atau arahkan kursor ke titik kota/kabupaten pada peta untuk melihat perkiraan luas kerusakan dan tingkat kerawanannya."
    )

    st.markdown("#### Ringkasan Perbandingan Pantai Utara (Pantura) vs Pantai Selatan (Pansela)")
    pantura_df = status_df[status_df["zona_pesisir"] == "Pantura"]
    pansela_df = status_df[status_df["zona_pesisir"] == "Pansela"]
    corridor_summary = pd.DataFrame(
        [
            {
                "Wilayah Pantai": "Pantai Utara (Pantura)",
                "Jumlah Daerah": f"{len(pantura_df)} Daerah",
                "Total Panjang Pantai": f"{pantura_df['panjang_garis_pantai_km'].sum():.1f} km",
                "Rata-rata Kerusakan": f"{pantura_df['kerusakan_aktif_ha'].mean():.1f} ha/bln",
                "Penyebab Utama": "Banjir Pasang (Rob), Tanah Ambles, Pengikisan Pantai",
            },
            {
                "Wilayah Pantai": "Pantai Selatan (Pansela)",
                "Jumlah Daerah": f"{len(pansela_df)} Daerah",
                "Total Panjang Pantai": f"{pansela_df['panjang_garis_pantai_km'].sum():.1f} km",
                "Rata-rata Kerusakan": f"{pansela_df['kerusakan_aktif_ha'].mean():.1f} ha/bln",
                "Penyebab Utama": "Ombak Besar Samudra Hindia & Pengikisan Tebing Pantai",
            },
        ]
    )
    st.dataframe(corridor_summary, width="stretch", hide_index=True)

    with st.expander("📋 Lihat Urutan Daerah Paling Rawan hingga Paling Aman (11 Kab/Kota)"):
        ranked = status_df.sort_values("kerusakan_aktif_ha", ascending=False)[
            [
                "nama_kabupaten_kota",
                "zona_pesisir",
                "lokasi_pantau",
                "panjang_garis_pantai_km",
                "kerusakan_2025_ha",
                "target_bulan_ha",
                "proyeksi_ha",
                "status_awam",
                "model_terbaik",
            ]
        ].rename(
            columns={
                "nama_kabupaten_kota": "Kabupaten / Kota",
                "zona_pesisir": "Wilayah",
                "lokasi_pantau": "Lokasi Pantau",
                "panjang_garis_pantai_km": "Panjang Pantai (km)",
                "kerusakan_2025_ha": "Rata-rata 2025 (ha/bln)",
                "target_bulan_ha": f"Perkiraan {target_label} (ha)",
                "proyeksi_ha": f"Rata-rata {horizon} Bln (ha/bln)",
                "status_awam": "Tingkat Rawan",
                "model_terbaik": "Metode Paling Tepat",
            }
        )
        st.dataframe(ranked, width="stretch", hide_index=True)


# ==============================================================================
# MODUL 3: PENYEBAB UTAMA KERUSAKAN PANTAI
# ==============================================================================
def render_modul_feature_importance(data: dict, selected_id: str) -> None:
    """Merender analisis faktor pemicu kerusakan pantai dengan bahasa sehari-hari."""
    st.subheader("3. Faktor Penyebab Utama Kerusakan Pesisir")

    df_fi = data["feature_importance"].copy()
    df_monthly = data["monthly"]
    coords_df = data["coords"]
    is_all = selected_id == ALL_REGENCIES_ID
    reg_name = (
        "Keseluruhan 11 Daerah Jawa Barat"
        if is_all
        else coords_df[coords_df["id_kabupaten"] == selected_id].iloc[0]["nama_kabupaten_kota"]
    )

    mode_fi = st.radio(
        "Pilih Kelompok Penyebab yang Ditampilkan",
        options=[
            "Semua Faktor Model (Termasuk Kebiasaan Bulan Sebelumnya)",
            "Hanya Faktor Alam & Bangunan Pelindung (Tanah, Laut, Cuaca, Tanggul)",
        ],
        horizontal=True,
    )

    if mode_fi.startswith("Hanya Faktor Alam"):
        non_physical = {"target_roll_mean_3", "target_lag_1", "target_lag_2", "bulan_sin", "bulan_cos", "zona_pantura"}
        fi_filtered = df_fi[~df_fi["fitur"].isin(non_physical) & ~df_fi["fitur"].str.startswith("kab_")].copy()
        fi_filtered["importance_pct"] = (
            fi_filtered["importance"] / fi_filtered["importance"].sum() * 100.0
        ).round(2)
        chart_title = "Peringkat Faktor Alam & Tanggul Paling Berpengaruh (Total 100%)"
    else:
        fi_filtered = df_fi.head(10).copy()
        chart_title = "10 Faktor Paling Berpengaruh Terhadap Luas Kerusakan Pantai"

    fi_filtered = fi_filtered.sort_values("importance_pct", ascending=False).head(10).reset_index(drop=True)
    meta_tuples = fi_filtered["fitur"].apply(build_feature_label)
    fi_filtered["label_ramah"] = [t[0] for t in meta_tuples]
    fi_filtered["kategori"] = [t[1] for t in meta_tuples]
    fi_filtered["arti"] = [t[2] for t in meta_tuples]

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
            text=[f"{v:.1f}%" for v in plot_df["importance_pct"]],
            textposition="outside",
            customdata=np.stack([plot_df["kategori"], plot_df["arti"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>Pengaruh: <b>%{x:.2f}%</b><br>Kelompok: %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        )
    )
    max_x = float(plot_df["importance_pct"].max()) if len(plot_df) else 35.0
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=15, color="#0F172A")),
        xaxis_title="Besar Pengaruh Terhadap Kerusakan (%)",
        yaxis_title="",
        xaxis=dict(range=[0, max_x * 1.18], showgrid=True, gridcolor="#E2E8F0"),
        height=440,
        margin=dict(l=15, r=30, t=55, b=25),
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, width="stretch")

    # Hitung angka kesimpulan secara dinamis dari CSV agar selalu cocok dengan model terbaru
    top4 = df_fi.head(4)
    top4_total = float(top4["importance_pct"].sum())
    top_names = [
        f"{build_feature_label(r['fitur'])[0]} (<b>{float(r['importance_pct']):.1f}%</b>)"
        for _, r in top4.iterrows()
    ]

    st.markdown("#### Penjelasan Singkat Faktor Penyebab")
    st.markdown(
        f"""
        <div class="priority-card priority-selected">
            Grafik di atas menunjukkan faktor apa saja yang paling menentukan besar-kecilnya kerusakan pantai
            menurut perhitungan <b>Random Forest ({len(df_fi)} faktor)</b>.<br><br>
            <b>Kesimpulan Utama:</b> Empat faktor teratas — yaitu {', '.join(top_names[:-1])}, dan {top_names[-1]} —
            sudah menyumbang sekitar <b>{top4_total:.1f}%</b> kekuatan perkiraan model. Artinya, kondisi tanah yang ambles,
            ketinggian daratan yang rendah, serta ada-tidaknya tanggul penahan ombak adalah penentu utama parah tidaknya kerusakan pesisir.
        </div>
        """,
        unsafe_allow_html=True,
    )

    jabar_latest = df_monthly[df_monthly["tahun"] == 2025]
    if is_all:
        reg_latest = jabar_latest
        total_tanggul_jabar = float(jabar_latest.groupby("id_kabupaten")["panjang_tanggul_pengaman_km"].last().sum())
        total_pantai_jabar = float(jabar_latest.groupby("id_kabupaten")["panjang_garis_pantai_km"].last().sum())
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card(
                "Rata-rata Tanah Ambles (Jabar)",
                f"{reg_latest['laju_penurunan_tanah_cm_thn'].mean():.2f} cm/thn",
                "Rata-rata kecepatan turunnya tanah di 11 pesisir Jabar.",
                accent="#DC2626",
            )
        with p2:
            render_kpi_card(
                "Rata-rata Tinggi Daratan",
                f"{reg_latest['elevasi_rata_rata_m'].mean():.1f} m",
                "Pantura cenderung rendah (~2 m), Pansela lebih tinggi (~12 m).",
                accent="#D97706",
            )
        with p3:
            render_kpi_card(
                "Total Tanggul Terpasang",
                f"{total_tanggul_jabar:.1f} km",
                f"Melindungi sebagian dari {total_pantai_jabar:.1f} km garis pantai Jabar.",
                accent="#0D9488",
            )
        with p4:
            render_kpi_card(
                "Rata-rata Ombak & Pasang Maks",
                f"{reg_latest['tinggi_gelombang_m'].mean():.2f} m / {reg_latest['tinggi_pasang_maks_m'].max():.2f} m",
                "Tinggi ombak rata-rata & puncak air pasang tertinggi 2025.",
                accent="#0F4C81",
            )
    else:
        reg_latest = df_monthly[df_monthly["id_kabupaten"] == selected_id].tail(12)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card(
                f"Tanah Ambles ({format_short_regency(reg_name)})",
                f"{reg_latest['laju_penurunan_tanah_cm_thn'].mean():.2f} cm/thn",
                f"Rata-rata Jabar: {jabar_latest['laju_penurunan_tanah_cm_thn'].mean():.2f} cm/thn",
                accent="#DC2626",
            )
        with p2:
            render_kpi_card(
                "Tinggi Daratan Pantai",
                f"{reg_latest['elevasi_rata_rata_m'].mean():.1f} m",
                f"Rata-rata Jabar: {jabar_latest['elevasi_rata_rata_m'].mean():.1f} m",
                accent="#D97706",
            )
        with p3:
            render_kpi_card(
                "Tanggul Penahan Ombak",
                f"{reg_latest['panjang_tanggul_pengaman_km'].iloc[-1]:.2f} km",
                f"Dari {reg_latest['panjang_garis_pantai_km'].iloc[-1]:.1f} km total panjang pantai",
                accent="#0D9488",
            )
        with p4:
            render_kpi_card(
                "Tinggi Ombak & Pasang Maks",
                f"{reg_latest['tinggi_gelombang_m'].mean():.2f} m / {reg_latest['tinggi_pasang_maks_m'].max():.2f} m",
                "Rata-rata tinggi ombak / puncak air pasang tertinggi",
                accent="#0F4C81",
            )


# ==============================================================================
# MODUL 4: SARAN PENANGANAN & PENCEGAHAN
# ==============================================================================
def build_mitigation_export_df(status_df: pd.DataFrame, pred_month: int, pred_year: int, horizon: int) -> pd.DataFrame:
    """Menyusun tabel saran penanganan siap unduh (CSV) berbahasa jelas."""
    target_label = f"{BULAN_INDO[pred_month]} {pred_year}"
    export_rows = []
    for _, r in status_df.sort_values("kerusakan_aktif_ha", ascending=False).iterrows():
        is_pantura = r["zona_pesisir"] == "Pantura"
        prioritas = (
            "Prioritas 1 (Paling Mendesak — Pantura)"
            if r["id_kabupaten"] in {"JB-04", "JB-01", "JB-02"}
            else (
                "Prioritas 2 (Mendesak — Pansela)"
                if r["id_kabupaten"] in {"JB-07", "JB-09", "JB-11"}
                else f"Prioritas 3 (Pemantauan Rutin — {r['zona_pesisir']})"
            )
        )
        rekomendasi = (
            "Bangun/tinggikan tanggul penahan ombak (seawall) dan batu pelapis pantai; tanam hutan bakau (mangrove); batasi penyedotan air tanah dalam."
            if is_pantura
            else "Pasang pemecah ombak di laut (breakwater) dan pelindung tebing pantai; atur jarak aman bangunan dari bibir pantai."
        )
        export_rows.append(
            {
                "Kode Wilayah": r["id_kabupaten"],
                "Kabupaten/Kota": r["nama_kabupaten_kota"],
                "Wilayah Pantai": format_zone_public(r["zona_pesisir"]),
                "Panjang Pantai (km)": r["panjang_garis_pantai_km"],
                "Tinggi Daratan (m)": r["elevasi_rata_rata_m"],
                "Tanah Ambles (cm/thn)": round(r["subsidence_cm_thn"], 2),
                "Rata-rata 2025 (ha/bln)": r["kerusakan_2025_ha"],
                f"Perkiraan {target_label} (ha)": r["target_bulan_ha"],
                f"Rata-rata {horizon} Bln (ha/bln)": r["proyeksi_ha"],
                "Tingkat Rawan": r["status_awam"],
                "Urutan Prioritas": prioritas,
                "Saran Penanganan Lapangan": rekomendasi,
            }
        )
    return pd.DataFrame(export_rows)


def build_policy_brief_text(export_df: pd.DataFrame, pred_month: int, pred_year: int, horizon: int) -> str:
    """Membuat ringkasan laporan teks mudah dibaca untuk warga dan petugas KKP."""
    target_label = f"{BULAN_INDO[pred_month]} {pred_year}"
    target_col = f"Perkiraan {target_label} (ha)"
    lines = [
        "RINGKASAN SARAN PENANGANAN KERUSAKAN PESISIR JAWA BARAT (KKP & MASYARAKAT)",
        f"Target Bulan/Tahun: {target_label} | Rentang Pantauan: {horizon} Bulan ({format_horizon_years(horizon)})",
        "=" * 76,
        "",
        "1. PRIORITAS 1 (PANTAI UTARA / PANTURA): Kab. Indramayu, Kab. Bekasi, Kab. Karawang",
        "   Masalah Utama : Tanah terus turun (ambles) dan banjir air pasang (rob) berulang di pantai landai.",
        "   Langkah Saran : Bangun/tinggikan tanggul penahan ombak, tanam sabuk hutan bakau (mangrove), kurangi sumur bor air tanah dalam.",
        "",
        "2. PRIORITAS 2 (PANTAI SELATAN / PANSELA): Kab. Sukabumi, Kab. Garut, Kab. Pangandaran",
        "   Masalah Utama : Ombak besar Samudra Hindia mengikis tebing dan bibir pantai.",
        "   Langkah Saran : Pasang pemecah ombak di laut, perkuat tebing pantai, dan jaga jarak aman bangunan dari pantai.",
        "",
        f"3. DAFTAR PERKIRAAN 11 KABUPATEN/KOTA ({target_label}):",
    ]
    for _, row in export_df.iterrows():
        lines.append(
            f"   - {row['Kabupaten/Kota']} ({row['Wilayah Pantai']}): "
            f"{row[target_col]:.1f} ha [{row['Tingkat Rawan']}] | {row['Urutan Prioritas']}"
        )
    return "\n".join(lines)


def render_modul_mitigasi(
    data: dict,
    forecasts_df: pd.DataFrame,
    selected_id: str,
    pred_month: int,
    pred_year: int,
    horizon: int,
) -> None:
    """Merender saran penanganan dan pencegahan sesuai wilayah pilihan & bulan/tahun target."""
    st.subheader("4. Saran Penanganan & Pencegahan Kerusakan Pesisir")
    target_label = f"{BULAN_INDO[pred_month]} {pred_year}"

    status_df = build_regency_status_table(
        data, forecasts_df, pred_month, pred_year, horizon, basis_code="target"
    )

    if selected_id == ALL_REGENCIES_ID:
        total_target = float(status_df["target_bulan_ha"].sum())
        total_2025 = float(status_df["kerusakan_2025_ha"].sum())
        sangat_tinggi_cnt = int((status_df["status_kerentanan"] == "Ekstrem").sum())
        tinggi_cnt = int((status_df["status_kerentanan"] == "Tinggi").sum())
        sedang_cnt = int((status_df["status_kerentanan"] == "Sedang").sum())
        rendah_cnt = int((status_df["status_kerentanan"] == "Rendah").sum())
        top_daerah = status_df.sort_values("target_bulan_ha", ascending=False).head(3)["nama_kabupaten_kota"].tolist()

        st.markdown(
            f"""
            <div class="priority-card priority-selected">
                <b>Ringkasan Keseluruhan Jawa Barat — Target {target_label}</b><br>
                <span style="color:#334155; font-size:0.93rem;">
                    Total perkiraan luas terdampak di 11 kabupaten/kota pada <b>{target_label}</b>:
                    <b>{total_target:,.1f} ha</b> (rata-rata tahun 2025: {total_2025:,.1f} ha/bln).<br>
                    Sebaran tingkat rawan: <b>{sangat_tinggi_cnt} Sangat Tinggi</b>, <b>{tinggi_cnt} Tinggi</b>,
                    <b>{sedang_cnt} Sedang</b>, dan <b>{rendah_cnt} Rendah</b>.<br>
                    <b>3 Daerah dengan Perkiraan Kerusakan Terluas:</b> {', '.join(top_daerah)}.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        sel = status_df[status_df["id_kabupaten"] == selected_id].iloc[0]
        sel_color = VULN_COLORS[sel["status_kerentanan"]]
        is_pantura = sel["zona_pesisir"] == "Pantura"

        aksi_spesifik = (
            "Fokus pada peninggian tanggul penahan ombak (<i>seawall</i>), penanaman hutan bakau (<i>mangrove</i>) di sekitar tambak, "
            "dan pembatasan penyedotan air tanah dalam agar tanah tidak semakin turun."
            if is_pantura
            else "Fokus pada pemasangan pemecah ombak di laut (<i>breakwater</i>), penguatan tebing pantai, dan "
            "penataan jarak aman bangunan dari bibir pantai agar terhindar dari ombak besar."
        )
        st.markdown(
            f"""
            <div class="priority-card priority-selected">
                <b>Saran Khusus Wilayah Pilihan: {sel['nama_kabupaten_kota']} ({format_zone_public(sel['zona_pesisir'])})</b>
                &nbsp;<span class="risk-pill" style="background:{sel_color};">{sel['status_awam']}</span><br>
                <span style="color:#334155; font-size:0.93rem;">
                    Perkiraan pada <b>{target_label}</b>: <b>{sel['target_bulan_ha']:.1f} ha</b>
                    (Rata-rata {horizon} bulan: {sel['proyeksi_ha']:.1f} ha/bln • Rata-rata 2025: {sel['kerusakan_2025_ha']:.1f} ha/bln •
                    Tanah turun: {sel['subsidence_cm_thn']:.2f} cm/thn).<br>
                    <b>Langkah Utama untuk Petugas &amp; Warga:</b> {aksi_spesifik}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="priority-card priority-p1">
            <h4 style="margin:0 0 6px 0; color:#991B1B;">
                PRIORITAS 1 (PANTAI UTARA / PANTURA): Kab. Indramayu, Kab. Bekasi, Kab. Karawang
            </h4>
            <p style="margin:0 0 8px 0; color:#334155;">
                <b>Kondisi Masalah:</b> Permukaan tanah terus turun (ambles) ditambah banjir air pasang (rob) berulang di pantai yang landai.
            </p>
            <b>Saran Tindakan Lapangan:</b>
            <ol style="margin-top:4px; margin-bottom:0; color:#1E293B;">
                <li>Membangun atau meninggikan tanggul penahan ombak dan pelapis batu di titik pantai paling rawan.</li>
                <li>Menanam kembali sabuk hijau hutan bakau (<i>mangrove</i>) untuk meredam tenaga ombak secara alami.</li>
                <li>Mengurangi pengambilan air tanah dalam berlebih di kawasan pesisir dan tambak.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="priority-card priority-p2">
            <h4 style="margin:0 0 6px 0; color:#92400E;">
                PRIORITAS 2 (PANTAI SELATAN / PANSELA): Kab. Sukabumi, Kab. Garut, Kab. Pangandaran
            </h4>
            <p style="margin:0 0 8px 0; color:#334155;">
                <b>Kondisi Masalah:</b> Ombak besar langsung dari Samudra Hindia mengikis tebing dan bibir pantai terbuka.
            </p>
            <b>Saran Tindakan Lapangan:</b>
            <ol style="margin-top:4px; margin-bottom:0; color:#1E293B;">
                <li>Memasang pemecah ombak di laut dan pelindung tebing pantai.</li>
                <li>Menetapkan batas jarak aman bangunan dari bibir pantai berdasarkan perkiraan pengikisan pantai.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    export_df = build_mitigation_export_df(status_df, pred_month, pred_year, horizon)
    policy_txt = build_policy_brief_text(export_df, pred_month, pred_year, horizon)

    st.markdown("#### Unduh Ringkasan Saran & Data Perkiraan")
    dl1, dl2 = st.columns([1, 1])
    with dl1:
        st.download_button(
            label=f"📥 Unduh Tabel Saran ({target_label} — CSV)",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"saran_mitigasi_pesisir_jabar_{pred_year}_{pred_month:02d}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label=f"📄 Unduh Ringkasan Laporan ({target_label} — TXT)",
            data=policy_txt.encode("utf-8"),
            file_name=f"ringkasan_laporan_pesisir_{pred_year}_{pred_month:02d}.txt",
            mime="text/plain",
            width="stretch",
        )

    with st.expander("📋 Lihat Tabel Lengkap 11 Kabupaten/Kota"):
        st.dataframe(export_df, width="stretch", hide_index=True)


# ==============================================================================
# TITIK MASUK UTAMA APLIKASI
# ==============================================================================
def main() -> None:
    inject_custom_css()
    data = load_static_data()
    forecasts_df = compute_all_forecasts_60m()

    modul, selected_id, pred_month, pred_year, effective_horizon = render_sidebar(
        data["coords"], data["metrics_summary"]
    )

    if modul.startswith("1."):
        render_modul_proyeksi(data, forecasts_df, selected_id, pred_month, pred_year, effective_horizon)
    elif modul.startswith("2."):
        render_modul_peta(data, forecasts_df, selected_id, pred_month, pred_year, effective_horizon)
    elif modul.startswith("3."):
        render_modul_feature_importance(data, selected_id)
    else:
        render_modul_mitigasi(data, forecasts_df, selected_id, pred_month, pred_year, effective_horizon)


if __name__ == "__main__":
    main()

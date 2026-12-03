import base64
from datetime import datetime
import os
import sqlite3
import tempfile

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
import streamlit as st
from ultralytics import YOLO
from xgboost import XGBRegressor

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Tilapia EWS | Smart Aquaculture",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DB_PATH = "telemetri_kolam.db"
HIST_CSV_PATH = "dataset_bersih_siap_train.csv"
MODEL_XGB_PATH = "model_mortalitas.pkl"
MODEL_YOLO_PATH = "best.pt"


# Helper konversi gambar lokal ke Base64
def get_image_base64(possible_paths):
  for path in possible_paths:
    if os.path.exists(path):
      ext = path.split(".")[-1].lower()
      mime = "jpeg" if ext in ["jpg", "jpeg"] else "png"
      with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
      return f"data:image/{mime};base64,{b64}"
  return None


# 2. Inisialisasi Database SQLite
def init_db():
  conn = sqlite3.connect(DB_PATH)
  cursor = conn.cursor()
  cursor.execute("""
        CREATE TABLE IF NOT EXISTS observasi_kolam (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu_input TEXT NOT NULL,
            sumber_media TEXT NOT NULL,
            suhu REAL NOT NULL,
            ph REAL NOT NULL,
            do REAL NOT NULL,
            turbidity REAL NOT NULL,
            normal_count INTEGER NOT NULL,
            gasping_count INTEGER NOT NULL,
            dead_count INTEGER NOT NULL,
            vsi_hari_ini REAL NOT NULL,
            delta_vsi REAL NOT NULL,
            target_mortalitas_72h REAL NOT NULL
        )
    """)
  conn.commit()
  conn.close()


def simpan_ke_db(data_dict):
  conn = sqlite3.connect(DB_PATH)
  cursor = conn.cursor()
  cursor.execute(
      """
        INSERT INTO observasi_kolam (
            waktu_input, sumber_media, suhu, ph, do, turbidity,
            normal_count, gasping_count, dead_count,
            vsi_hari_ini, delta_vsi, target_mortalitas_72h
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
      (
          data_dict["waktu_input"],
          data_dict["sumber_media"],
          data_dict["suhu"],
          data_dict["ph"],
          data_dict["do"],
          data_dict["turbidity"],
          data_dict["normal_count"],
          data_dict["gasping_count"],
          data_dict["dead_count"],
          data_dict["vsi_hari_ini"],
          data_dict["delta_vsi"],
          data_dict["target_mortalitas_72h"],
      ),
  )
  conn.commit()
  conn.close()


def baca_semua_db():
  conn = sqlite3.connect(DB_PATH)
  df_db = pd.read_sql_query(
      "SELECT * FROM observasi_kolam ORDER BY id DESC", conn
  )
  conn.close()
  return df_db


init_db()

# 3. Custom CSS: Modern Obsidian Black & Industrial Yellow + Mobile Responsive
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #0B0C0E;
        color: #F4F4F5;
    }

    /* Header Bawaan Streamlit: Transparan & Tombol Garis 3 di Pojok Kiri Atas */
    header[data-testid="stHeader"] {
        background-color: rgba(11, 12, 14, 0.88) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #1E2028;
    }

    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"] {
        background-color: #14161A !important;
        border: 1px solid #2E323C !important;
        border-radius: 8px !important;
        width: 38px !important;
        height: 38px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: border-color 0.2s ease;
    }
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stSidebarCollapseButton"]:hover {
        border-color: #FACC15 !important;
    }

    .block-container {
        padding-top: 4.2rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }

    /* Sidebar Drawer (Khusus Logo & Menu Navigasi) */
    section[data-testid="stSidebar"] {
        background-color: #101216;
        border-right: 1px solid #242730;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .sidebar-logo-wrap {
        padding: 0.3rem 0 1rem 0;
        border-bottom: 1px solid #242730;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: flex-start;
    }
    .sidebar-logo-wrap img {
        max-height: 44px;
        width: auto;
        object-fit: contain;
    }

    .sidebar-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #71717A;
        margin: 0.5rem 0 0.6rem 0;
    }

    /* Menu Navigasi Web di Sidebar (Hilangkan bulatan radio sepenuhnya) */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 8px;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: #14161A;
        border: 1px solid #242730;
        border-radius: 8px;
        padding: 0.7rem 0.95rem !important;
        margin: 0 !important;
        cursor: pointer;
        transition: all 0.18s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: #181B20;
        border-color: #FACC15;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background-color: #FACC15 !important;
        border-color: #FACC15 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] p,
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #0B0C0E !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child,
    section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #E4E4E7 !important;
        margin: 0 !important;
    }

    /* Slider Styling di Halaman Utama */
    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"] {
        display: none !important;
    }
    div[data-testid="stSlider"] {
        background-color: #14161A;
        border: 1px solid #262932;
        border-radius: 8px;
        padding: 0.75rem 0.95rem 0.65rem 0.95rem;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stSlider"]:hover {
        border-color: #3F3F46;
    }
    div[data-testid="stSlider"] label p {
        font-size: 0.83rem;
        font-weight: 600;
        color: #E4E4E7;
    }

    /* Tombol Utama & Sekunder */
    div.stButton > button[kind="primary"] {
        background-color: #FACC15;
        color: #0B0C0E;
        font-weight: 700;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #EAB308;
        color: #0B0C0E;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #181B20;
        color: #F4F4F5;
        border: 1px solid #2E323C;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.6rem 1rem;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #FACC15;
        color: #FACC15;
    }

    /* Top Brand Bar (Logo di Pojok Kiri Atas) */
    .top-brand-bar {
        display: flex;
        align-items: center;
        gap: 16px;
        background-color: #14161A;
        border: 1px solid #262932;
        border-left: 4px solid #FACC15;
        border-radius: 10px;
        padding: 1rem 1.4rem;
        margin-bottom: 1.5rem;
    }
    .brand-logo-box {
        display: flex;
        align-items: center;
        flex-shrink: 0;
    }
    .brand-logo-box img {
        height: 46px;
        width: auto;
        object-fit: contain;
    }
    .brand-divider {
        width: 1px;
        height: 40px;
        background-color: #2A2E39;
        flex-shrink: 0;
    }
    .brand-info {
        display: flex;
        flex-direction: column;
    }
    .header-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        color: #FACC15;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .header-title {
        font-size: clamp(1.2rem, 2.5vw, 1.55rem);
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.25;
        letter-spacing: -0.01em;
    }
    .header-subtitle {
        font-size: 0.85rem;
        color: #9CA3AF;
        margin: 0.2rem 0 0 0;
    }

    /* Section Header Panel */
    .panel-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #E4E4E7;
        border-bottom: 1px solid #242730;
        padding-bottom: 0.55rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .panel-accent {
        display: inline-block;
        width: 8px;
        height: 8px;
        background-color: #FACC15;
        border-radius: 2px;
        flex-shrink: 0;
    }

    /* Kartu Metrik Custom */
    .metric-card {
        background-color: #14161A;
        border: 1px solid #262932;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-sizing: border-box;
    }
    .metric-card:hover {
        border-color: #FACC15;
    }
    .metric-card.highlight {
        border-top: 3px solid #FACC15;
        background: linear-gradient(180deg, rgba(250, 204, 21, 0.07) 0%, #14161A 100%);
    }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9CA3AF;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: clamp(1.25rem, 2vw, 1.5rem);
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .metric-value.yellow {
        color: #FACC15;
    }
    .metric-delta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #A1A1AA;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Kartu Prediksi & Status */
    .prediction-box {
        background-color: #14161A;
        border: 1px solid #262932;
        border-radius: 10px;
        padding: 1.3rem;
        margin-bottom: 1rem;
    }
    .pred-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: clamp(2rem, 4vw, 2.5rem);
        font-weight: 700;
        line-height: 1;
        margin: 0.45rem 0 0.75rem 0;
    }
    .progress-track {
        width: 100%;
        height: 8px;
        background-color: #242730;
        border-radius: 99px;
        overflow: hidden;
    }
    .progress-fill {
        height: 100%;
        border-radius: 99px;
        transition: width 0.4s ease;
    }

    .status-banner {
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        border: 1px solid;
    }
    .status-kritis {
        background-color: rgba(239, 68, 68, 0.08);
        border-color: rgba(239, 68, 68, 0.45);
        border-left: 4px solid #EF4444;
    }
    .status-waspada {
        background-color: rgba(250, 204, 21, 0.08);
        border-color: rgba(250, 204, 21, 0.45);
        border-left: 4px solid #FACC15;
    }
    .status-aman {
        background-color: rgba(16, 185, 129, 0.08);
        border-color: rgba(16, 185, 129, 0.45);
        border-left: 4px solid #10B981;
    }
    .status-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .status-desc {
        font-size: 0.88rem;
        color: #E4E4E7;
        margin: 0;
    }

    /* Kartu Dokumentasi & Tutorial */
    .sop-card, .doc-card {
        background-color: #14161A;
        border: 1px solid #262932;
        border-radius: 8px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }
    .sop-title, .doc-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #FACC15;
        margin-bottom: 0.65rem;
    }
    .sop-list, .doc-list {
        margin: 0;
        padding-left: 1.2rem;
        color: #D4D4D8;
        font-size: 0.89rem;
        line-height: 1.65;
    }
    .doc-text {
        color: #D4D4D8;
        font-size: 0.9rem;
        line-height: 1.68;
        margin-bottom: 0.6rem;
    }

    .step-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        color: #0B0C0E;
        background-color: #FACC15;
        padding: 2px 8px;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 0.5rem;
    }

   /* Kartu Profil Pembuat (Foto di Kiri, Nama di Kanan) */
    .creator-card {
        background: linear-gradient(135deg, #14161A 0%, #101216 100%);
        border: 1px solid #2E323C;
        border-left: 4px solid #FACC15;
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        display: flex;
        flex-direction: row;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1.2rem;
        margin-top: 0.5rem;
    }
    .creator-left {
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        gap: 20px !important;
        flex: 1 1 auto;
    }
    .creator-avatar-wrap {
        width: 200px !important;
        height: 200px !important;
        min-width: 92px !important;
        border-radius: 50% !important;
        border: 2.5px solid #FACC15 !important;
        background-color: #F7F5EE !important;
        overflow: hidden !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    .creator-avatar {
        width: 100% !important;
        height: 100% !important;
        object-fit: cover !important;
        object-position: center 50% !important;
        transform: scale(1.2);
        transform-origin: center 40%;
        display: block !important;
    }
    .creator-info {
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .creator-name {
        font-size: 1.2rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .creator-role {
        font-size: 0.88rem;
        color: #FACC15;
        font-weight: 600;
        margin: 0 0 0.2rem 0;
    }
    .creator-inst {
        font-size: 0.83rem;
        color: #9CA3AF;
        margin: 0;
    }
    .creator-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .c-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #E4E4E7;
        background-color: #1C1F26;
        border: 1px solid #2E323C;
        padding: 4px 10px;
        border-radius: 6px;
    }

    .empty-state {
        background-color: #14161A;
        border: 1px dashed #3F3F46;
        border-radius: 10px;
        padding: 2.5rem 1.2rem;
        text-align: center;
        color: #9CA3AF;
        margin-top: 0.5rem;
    }
    .empty-state strong {
        color: #FACC15;
        display: block;
        font-size: 0.9rem;
        margin-bottom: 0.35rem;
        letter-spacing: 0.04em;
    }

    [data-testid="stFileUploader"] {
        background-color: #14161A;
        border: 1px solid #262932;
        border-radius: 8px;
        padding: 0.65rem;
    }

    .katex-display {
        overflow-x: auto;
        overflow-y: hidden;
        padding: 0.4rem 0;
    }

    /* RESPONSIVE MOBILE (Layar HP <= 768px) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 3.8rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        .top-brand-bar {
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
            padding: 0.9rem 1rem;
        }
        .brand-divider {
            display: none;
        }
        .brand-logo-box img {
            height: 36px;
        }
        /* 4 kartu metrik menjadi grid 2x2 di layar HP */
        div[data-testid="stHorizontalBlock"]:has(.metric-card) {
            display: grid !important;
            grid-template-columns: repeat(2, 1fr) !important;
            gap: 10px !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.metric-card) > div[data-testid="stColumn"] {
            width: 100% !important;
            min-width: 0 !important;
        }
        .metric-card {
            height: 102px;
            padding: 0.75rem 0.85rem;
        }
        .creator-card {
            padding: 1.1rem;
        }
        .creator-avatar, .creator-avatar-fallback {
            width: 68px;
            height: 68px;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)

# 4. Sidebar Menu Navigasi (Hanya Logo & Pilihan Halaman)
logo_src = get_image_base64(["assets/logo.png", "logo.png"])
logo_html = (
    f'<img src="{logo_src}" alt="Logo IPB & Departemen">'
    if logo_src
    else (
        '<span style="font-family: JetBrains Mono, monospace; font-size:'
        ' 0.75rem; color: #FACC15; font-weight: 700;">IPB UNIVERSITY &bull;'
        " ITK</span>"
    )
)

with st.sidebar:
  st.markdown(
      f'<div class="sidebar-logo-wrap">{logo_html}</div>',
      unsafe_allow_html=True,
  )
  st.markdown(
      '<div class="sidebar-section-label">Menu Navigasi</div>',
      unsafe_allow_html=True,
  )

  halaman = st.radio(
      "Pilih Halaman",
      options=["Dashboard Utama", "About Project", "Tutorial"],
      label_visibility="collapsed",
  )

# 5. Header Utama (Logo di Pojok Kiri Atas)
st.markdown(
    f"""
<div class="top-brand-bar">
    <div class="brand-logo-box">{logo_html}</div>
    <div class="brand-divider"></div>
    <div class="brand-info">
        <div class="header-tag">Smart Aquaculture &bull; Early Warning System</div>
        <h1 class="header-title">Tilapia Mortality &amp; Stress Monitoring</h1>
        <p class="header-subtitle">Deteksi perilaku permukaan berbasis YOLOv11 dan prediksi mortalitas 72 jam berbasis XGBoost.</p>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# 6. Load Model YOLOv11 & XGBoost
@st.cache_resource
def load_yolo():
  return YOLO(MODEL_YOLO_PATH)


@st.cache_resource
def load_xgb():
  return joblib.load(MODEL_XGB_PATH)


def hitung_deteksi_frame(yolo_model, frame_rgb, conf):
  results = yolo_model.predict(frame_rgb, conf=conf, verbose=False)
  annotated_bgr = results[0].plot()
  annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

  names = yolo_model.names
  counts = {"healthy_fish": 0, "gasping_surface": 0, "dead_fish": 0}
  for box in results[0].boxes:
    cls_id = int(box.cls[0])
    cls_name = names[cls_id]
    if cls_name in counts:
      counts[cls_name] += 1

  total = sum(counts.values())
  vsi = (counts["gasping_surface"] / total) * 100.0 if total > 0 else 0.0
  return annotated_rgb, counts, vsi


# ==============================================================================
# HALAMAN 1: DASHBOARD UTAMA
# ==============================================================================
if halaman == "Dashboard Utama":
  try:
    yolo_model = load_yolo()
    xgb_model = load_xgb()
  except Exception as e:
    st.error(
        f"Inisialisasi model gagal. Pastikan file '{MODEL_YOLO_PATH}' dan"
        f" '{MODEL_XGB_PATH}' berada di folder kerja. Detail: {e}"
    )
    st.stop()

  # PANEL 01: INPUT PARAMETER KUALITAS AIR & KALIBRASI (LANGSUNG DI TAMPILAN UTAMA)
  st.markdown(
      '<div class="panel-title"><span class="panel-accent"></span>01 / Input'
      " Parameter Kualitas Air &amp; Baseline Kalibrasi</div>",
      unsafe_allow_html=True,
  )

  p_col1, p_col2, p_col3 = st.columns(3, gap="medium")
  with p_col1:
    suhu = st.slider("Suhu Air (°C)", 20.0, 38.0, 28.5, step=0.1)
    turbidity = st.slider(
        "Kekeruhan / Turbidity (NTU)", 0.0, 200.0, 25.0, step=1.0
    )
  with p_col2:
    ph = st.slider("Derajat Keasaman (pH)", 4.0, 10.0, 7.2, step=0.1)
    vsi_kemarin = st.slider("Skor VSI H-1 (%)", 0.0, 100.0, 5.0, step=1.0)
  with p_col3:
    do = st.slider("Dissolved Oxygen / DO (mg/L)", 0.5, 10.0, 5.5, step=0.1)
    conf_thresh = st.slider(
        "Confidence Threshold Deteksi", 0.10, 0.90, 0.35, step=0.05
    )

  st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

  # PANEL 02 & PANEL 03: PEMANTAUAN VISUAL & PREDIKSI MORTALITAS
  col_vis, col_pred = st.columns([1.25, 1], gap="large")

  with col_vis:
    st.markdown(
        '<div class="panel-title"><span class="panel-accent"></span>02 /'
        " Pemantauan Visual Permukaan (YOLOv11)</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Unggah foto atau video permukaan kolam budidaya (JPG, PNG, MP4, AVI,"
        " MOV)",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
      file_ext = uploaded_file.name.split(".")[-1].lower()
      is_video = file_ext in ["mp4", "avi", "mov"]

      if not is_video:
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)
        annotated_rgb, counts, vsi_hari_ini = hitung_deteksi_frame(
            yolo_model, img_array, conf_thresh
        )
        st.image(annotated_rgb, use_container_width=True)
      else:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}")
        tfile.write(uploaded_file.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        durasi_detik = max(1, int(total_frames / fps))

        detik_pilih = st.slider(
            "Posisi Detik Pemantauan Frame Video",
            min_value=0,
            max_value=max(0, durasi_detik - 1),
            value=0,
            step=1,
        )

        target_frame_idx = min(
            int(detik_pilih * fps), max(0, total_frames - 1)
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
        ret, frame_bgr = cap.read()
        cap.release()
        os.unlink(tfile.name)

        if ret:
          frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
          annotated_rgb, counts, vsi_hari_ini = hitung_deteksi_frame(
              yolo_model, frame_rgb, conf_thresh
          )
          st.image(annotated_rgb, use_container_width=True)
        else:
          st.error("Gagal membaca frame dari berkas video.")
          vsi_hari_ini = None

      if vsi_hari_ini is not None:
        delta_vsi = vsi_hari_ini - vsi_kemarin

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)

        with m1:
          st.markdown(
              f"""
                    <div class="metric-card">
                        <div class="metric-label">Normal</div>
                        <div class="metric-value">{counts['healthy_fish']}</div>
                        <div class="metric-delta">ekor normal</div>
                    </div>
                    """,
              unsafe_allow_html=True,
          )

        with m2:
          st.markdown(
              f"""
                    <div class="metric-card">
                        <div class="metric-label">Megap-Megap</div>
                        <div class="metric-value">{counts['gasping_surface']}</div>
                        <div class="metric-delta">stres oksigen</div>
                    </div>
                    """,
              unsafe_allow_html=True,
          )

        with m3:
          st.markdown(
              f"""
                    <div class="metric-card">
                        <div class="metric-label">Mortalitas</div>
                        <div class="metric-value">{counts['dead_fish']}</div>
                        <div class="metric-delta">ikan mengambang</div>
                    </div>
                    """,
              unsafe_allow_html=True,
          )

        with m4:
          st.markdown(
              f"""
                    <div class="metric-card highlight">
                        <div class="metric-label">Skor VSI</div>
                        <div class="metric-value yellow">{vsi_hari_ini:.1f}%</div>
                        <div class="metric-delta">{delta_vsi:+.1f}% vs H-1</div>
                    </div>
                    """,
              unsafe_allow_html=True,
          )

    else:
      st.markdown(
          """
            <div class="empty-state">
                <strong>MENUNGGU INPUT CITRA ATAU VIDEO KOLAM</strong>
                Unggah foto atau rekaman video sudut pandang atas (JPG, PNG, MP4, AVI, MOV) untuk memulai deteksi populasi dan ekstraksi Visual Stress Index.
            </div>
            """,
          unsafe_allow_html=True,
      )
      vsi_hari_ini = None

  with col_pred:
    st.markdown(
        '<div class="panel-title"><span class="panel-accent"></span>03 /'
        " Analisis Risiko &amp; Prediksi (XGBoost)</div>",
        unsafe_allow_html=True,
    )

    if vsi_hari_ini is not None:
      input_data = pd.DataFrame(
          [[suhu, ph, do, turbidity, vsi_hari_ini, delta_vsi]],
          columns=[
              "suhu",
              "ph",
              "do",
              "turbidity",
              "vsi_hari_ini",
              "delta_vsi",
          ],
      )

      pred_mortalitas = float(
          np.clip(xgb_model.predict(input_data)[0], 0.0, 100.0)
      )

      if counts["dead_fish"] > 0 or pred_mortalitas >= 35.0:
        level = "KRITIS"
        bar_color = "#EF4444"
        banner_class = "status-kritis"
        badge_color = "#EF4444"
        status_text = (
            "Terdeteksi indikasi bahaya kematian massal atau mortalitas aktual"
            " di permukaan kolam."
        )
        rekomendasi = [
            (
                "Aktifkan seluruh unit kincir air dan aerator pada kapasitas"
                " maksimal segera."
            ),
            (
                "Evakuasi ikan mati (dead_fish) dari kolam untuk mencegah"
                " dekomposisi dan lonjakan amonia."
            ),
            (
                "Lakukan pergantian air (water exchange) sebesar 20-30% dan"
                " hentikan pemberian pakan sementara."
            ),
        ]
      elif pred_mortalitas >= 15.0 or vsi_hari_ini >= 20.0 or do < 4.0:
        level = "WASPADA"
        bar_color = "#FACC15"
        banner_class = "status-waspada"
        badge_color = "#FACC15"
        status_text = (
            "Terdeteksi gejala stres respirasi atau penurunan kualitas oksigen"
            " terlarut."
        )
        rekomendasi = [
            (
                "Tingkatkan durasi operasional aerasi tambahan, khususnya pada"
                " malam hingga dini hari."
            ),
            (
                "Kurangi dosis pakan harian sebesar 30-50% untuk menekan"
                " konsumsi oksigen metabolik ikan."
            ),
            (
                "Lakukan pemantauan ulang parameter DO dan visual permukaan"
                " dalam interval 3-6 jam."
            ),
        ]
      else:
        level = "AMAN"
        bar_color = "#10B981"
        banner_class = "status-aman"
        badge_color = "#10B981"
        status_text = (
            "Parameter lingkungan dan aktivitas renang ikan berada dalam batas"
            " optimal budidaya."
        )
        rekomendasi = [
            (
                "Pertahankan jadwal pemberian pakan normal sesuai rasio bobot"
                " biomassa (Feeding Rate)."
            ),
            (
                "Jaga kestabilan sirkulasi aerasi dan pencatatan kualitas air"
                " harian."
            ),
        ]

      st.markdown(
          f"""
            <div class="prediction-box">
                <div class="metric-label">Estimasi Risiko Mortalitas (Horizon 72 Jam)</div>
                <div class="pred-score" style="color: {bar_color};">{pred_mortalitas:.2f}%</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {min(pred_mortalitas, 100.0)}%; background-color: {bar_color};"></div>
                </div>
            </div>
            """,
          unsafe_allow_html=True,
      )

      st.markdown(
          f"""
            <div class="status-banner {banner_class}">
                <div class="status-badge" style="color: {badge_color};">STATUS SISTEM: {level}</div>
                <p class="status-desc">{status_text}</p>
            </div>
            """,
          unsafe_allow_html=True,
      )

      list_html = "".join([f"<li>{item}</li>" for item in rekomendasi])
      st.markdown(
          f"""
            <div class="sop-card">
                <div class="sop-title">Protokol Tindakan Operasional</div>
                <ul class="sop-list">{list_html}</ul>
            </div>
            """,
          unsafe_allow_html=True,
      )

    else:
      st.markdown(
          """
            <div class="empty-state">
                <strong>MENUNGGU DATA TELEMETRI</strong>
                Hasil prediksi probabilitas mortalitas dan protokol rekomendasi akan dikalkulasi otomatis setelah citra atau video kolam diproses.
            </div>
            """,
          unsafe_allow_html=True,
      )

  # PANEL 04: DATABASE & CONTINUOUS LEARNING
  st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
  st.markdown(
      '<div class="panel-title"><span class="panel-accent"></span>04 / Database'
      " Telemetri &amp; Pembaruan Model (Continuous Learning)</div>",
      unsafe_allow_html=True,
  )

  col_db_input, col_db_view = st.columns([1, 1.4], gap="large")

  with col_db_input:
    st.markdown("**Simpan Observasi Saat Ini ke Database**")
    if vsi_hari_ini is not None:
      label_aktual = st.number_input(
          "Label Mortalitas Aktual / Validasi Lapangan 72 Jam (%)",
          min_value=0.0,
          max_value=100.0,
          value=round(pred_mortalitas, 2),
          step=0.5,
          help=(
              "Isi angka mortalitas aktual kolam setelah pengamatan 72 jam"
              " sebagai ground-truth untuk training ulang XGBoost."
          ),
      )

      if st.button(
          "Simpan Data ke Database SQLite",
          type="secondary",
          use_container_width=True,
      ):
        simpan_ke_db({
            "waktu_input": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sumber_media": uploaded_file.name,
            "suhu": float(suhu),
            "ph": float(ph),
            "do": float(do),
            "turbidity": float(turbidity),
            "normal_count": int(counts["healthy_fish"]),
            "gasping_count": int(counts["gasping_surface"]),
            "dead_count": int(counts["dead_fish"]),
            "vsi_hari_ini": round(float(vsi_hari_ini), 2),
            "delta_vsi": round(float(delta_vsi), 2),
            "target_mortalitas_72h": round(float(label_aktual), 2),
        })
        st.success("Data observasi berhasil disimpan ke telemetri_kolam.db.")
    else:
      st.caption(
          "Unggah foto atau video terlebih dahulu pada Panel 02 untuk"
          " mengaktifkan penyimpanan observasi baru ke database."
      )

    st.markdown(
        "<hr style='border-color: #242730; margin: 1rem 0;'>",
        unsafe_allow_html=True,
    )
    st.markdown("**Pembaruan Bobot Model Prediksi**")
    st.caption(
        "Menggabungkan dataset historis awal dengan seluruh rekaman baru di"
        " database SQLite untuk melatih ulang XGBoost."
    )

    if st.button(
        "Latih Ulang Model XGBoost Sekarang",
        type="primary",
        use_container_width=True,
    ):
      df_baru = baca_semua_db()
      fitur = ["suhu", "ph", "do", "turbidity", "vsi_hari_ini", "delta_vsi"]
      target = "target_mortalitas_72h"

      daftar_df = []
      if os.path.exists(HIST_CSV_PATH):
        df_hist = pd.read_csv(HIST_CSV_PATH)
        if all(col in df_hist.columns for col in fitur + [target]):
          daftar_df.append(df_hist[fitur + [target]])

      if len(df_baru) > 0:
        daftar_df.append(df_baru[fitur + [target]])

      if len(daftar_df) == 0:
        st.error(
            "Tidak ditemukan dataset historis maupun data baru di database"
            " untuk dilatih."
        )
      else:
        df_gabungan = pd.concat(daftar_df, ignore_index=True).dropna()
        if len(df_gabungan) < 10:
          st.warning(
              "Minimal dibutuhkan 10 baris data gabungan untuk melakukan"
              " pembagian latih/uji."
          )
        else:
          X = df_gabungan[fitur]
          y = df_gabungan[target]
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.2, random_state=42
          )

          model_baru = XGBRegressor(
              n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
          )
          model_baru.fit(X_train, y_train)
          pred_uji = model_baru.predict(X_test)

          mae_baru = mean_absolute_error(y_test, pred_uji)
          rmse_baru = root_mean_squared_error(y_test, pred_uji)
          r2_baru = r2_score(y_test, pred_uji)

          joblib.dump(model_baru, MODEL_XGB_PATH)
          load_xgb.clear()

          st.success(
              f"Model XGBoost diperbarui menggunakan {len(df_gabungan)} total"
              f" sampel. MAE: {mae_baru:.2f}% | RMSE: {rmse_baru:.2f}% | R2:"
              f" {r2_baru:.3f}"
          )

  with col_db_view:
    df_tampil = baca_semua_db()
    total_hist = (
        len(pd.read_csv(HIST_CSV_PATH)) if os.path.exists(HIST_CSV_PATH) else 0
    )
    st.markdown(
        f"**Log Rekaman Database Lokal (`telemetri_kolam.db`)** &mdash;"
        f" Tersimpan **{len(df_tampil)}** observasi baru (+ **{total_hist}**"
        " data historis)"
    )

    if len(df_tampil) > 0:
      st.dataframe(
          df_tampil[[
              "id",
              "waktu_input",
              "suhu",
              "do",
              "ph",
              "vsi_hari_ini",
              "target_mortalitas_72h",
          ]],
          use_container_width=True,
          height=240,
          hide_index=True,
      )
    else:
      st.info(
          "Belum ada observasi baru yang disimpan. Gunakan panel di sebelah"
          " kiri setelah menganalisis foto/video untuk menambahkan data ke"
          " database."
      )

# ==============================================================================
# HALAMAN 2: ABOUT PROJECT (LATAR BELAKANG, METODE & FOTO PROFIL PEMBUAT)
# ==============================================================================
elif halaman == "About Project":
  st.markdown(
      '<div class="panel-title"><span class="panel-accent"></span>Tentang'
      " Proyek &amp; Metodologi Ilmiah</div>",
      unsafe_allow_html=True,
  )

  st.markdown(
      """
    <div class="doc-card">
        <div class="doc-title">1. Latar Belakang &amp; Urgensi Sistem</div>
        <p class="doc-text">
            Dalam budidaya intensif ikan nila (<em>Oreochromis niloticus</em>), penurunan kualitas lingkungan perairan—terutama deplesi oksigen terlarut (<em>Dissolved Oxygen</em>) dan fluktuasi suhu ekstrem—sering kali memicu kematian massal secara mendadak. Secara fisiologis, sebelum mengalami mortalitas, ikan nila menunjukkan respons perilaku awal berupa <em>Aquatic Surface Respiration</em> (ASR), yaitu berenang naik ke permukaan dan menyembulkan mulut untuk mengambil oksigen dari lapisan film permukaan air.
        </p>
        <p class="doc-text">
            Pemantauan manual secara berkala sering terlambat menangkap fase transisi stres ini, sementara sensor kualitas air saja tidak merepresentasikan respons biologis aktual ikan di dalam kolam. Sistem ini mengintegrasikan pemantauan visual perilaku permukaan berbasis <strong>Computer Vision (YOLOv11)</strong> dengan pemodelan prediktif multivariat berbasis <strong>Machine Learning (XGBoost)</strong> untuk memberikan peringatan dini 72 jam sebelum puncak mortalitas terjadi.
        </p>
    </div>
    """,
      unsafe_allow_html=True,
  )

  m_col1, m_col2 = st.columns(2, gap="large")

  with m_col1:
    st.markdown(
        """
        <div class="doc-card">
            <div class="doc-title">2. Modul Deteksi Visual (YOLOv11)</div>
            <p class="doc-text">
                Arsitektur <strong>YOLOv11 (You Only Look Once v11)</strong> digunakan untuk mendeteksi objek ikan secara real-time dari sudut pandang atas permukaan kolam (<em>top-down view</em>) ke dalam 3 kelas target:
            </p>
            <ul class="doc-list">
                <li><strong>healthy_fish:</strong> Ikan nila berenang normal di bawah lapisan permukaan air tanpa gangguan respirasi.</li>
                <li><strong>gasping_surface:</strong> Ikan menyembulkan mulut ke permukaan air disertai lingkaran riak kecil sebagai indikator stres oksigen akut.</li>
                <li><strong>dead_fish:</strong> Ikan mati yang mengambang diam dengan posisi tubuh miring atau terbalik di permukaan.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="doc-card">
            <div class="doc-title">3. Formulasi Visual Stress Index (VSI)</div>
            <p class="doc-text">
                Output deteksi objek dari YOLOv11 dikonversi menjadi fitur kuantitatif bernama <strong>Visual Stress Index (VSI)</strong> yang mengukur proporsi populasi ikan yang mengalami stres respirasi permukaan terhadap total ikan terdeteksi:
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.latex(
        r"\text{VSI}_t = \frac{N_{\text{gasping}}}{N_{\text{healthy}} +"
        r" N_{\text{gasping}} + N_{\text{dead}}} \times 100\%"
    )
    st.markdown(
        """
        <div class="doc-card">
            <p class="doc-text">
                Untuk menangkap dinamika perubahan kondisi dari hari ke hari, sistem menghitung fitur selisih temporal (<strong>Delta VSI</strong>) terhadap pengamatan hari sebelumnya (H-1):
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.latex(r"\Delta \text{VSI} = \text{VSI}_t - \text{VSI}_{t-1}")

  with m_col2:
    st.markdown(
        """
        <div class="doc-card">
            <div class="doc-title">4. Modul Prediksi Mortalitas (XGBoost Regressor)</div>
            <p class="doc-text">
                <strong>XGBoost (Extreme Gradient Boosting)</strong> adalah algoritma <em>ensemble learning</em> berbasis pohon keputusan berantai yang membangun model prediktif secara bertahap untuk meminimalkan kesalahan residual dari pohon sebelumnya.
            </p>
            <p class="doc-text">
                Model dilatih menggunakan 6 variabel input multivariat (<strong>Suhu, pH, DO, Turbidity, VSI, dan Delta VSI</strong>) untuk memprediksi persentase risiko mortalitas pada horizon waktu 72 jam ke depan:
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.latex(
        r"\hat{y}_i = \sum_{k=1}^{K} f_k(x_i), \quad f_k \in \mathcal{F}"
    )
    st.markdown(
        """
        <div class="doc-card">
            <p class="doc-text">
                Evaluasi akurasi model regresi diukur menggunakan metrik <strong>Mean Absolute Error (MAE)</strong>, <strong>Root Mean Square Error (RMSE)</strong>, dan <strong>Koefisien Determinasi (R²)</strong> pada data uji terpisah.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="doc-card">
            <div class="doc-title">5. Referensi Ilmiah Utama</div>
            <ul class="doc-list">
                <li><strong>YOLOv11:</strong> Jocher, G., &amp; Qiu, J. (2024). <em>Ultralytics YOLO11</em>. Ultralytics.</li>
                <li><strong>XGBoost:</strong> Chen, T., &amp; Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. <em>Proceedings of the 22nd ACM SIGKDD</em>, 785-794.</li>
                <li><strong>Perilaku Respirasi Ikan:</strong> Kramer, D. L. (1987). Dissolved Oxygen and Fish Behavior. <em>Environmental Biology of Fishes</em>, 18(2), 81-92.</li>
                <li><strong>Computer Vision Akuakultur:</strong> Li, D., et al. (2020). Automatic Recognition Methods of Fish Feeding Behavior in Aquaculture. <em>Aquaculture</em>, 528, 735508.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

  # Section Profil Pembuat dengan Foto Pribadi
  st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
  st.markdown(
      '<div class="panel-title"><span class="panel-accent"></span>Pengembang'
      " Sistem (Developer Profile)</div>",
      unsafe_allow_html=True,
  )

  profil_src = get_image_base64([
      "assets/profil.jpg",
      "assets/profil.png",
      "assets/profil.jpeg",
      "profil.jpg",
      "profil.png",
  ])
  if profil_src:
    avatar_html = (
        '<div class="creator-avatar-wrap">'
        f'<img src="{profil_src}" class="creator-avatar" alt="Foto Zilly'
        ' Caesar Ibrahim">'
        "</div>"
    )
  else:
    avatar_html = '<div class="creator-avatar-fallback">ZCI</div>'

  st.markdown(
      f"""
    <div class="creator-card">
        <div class="creator-left">
        {avatar_html}
        <div class="creator-info">
        <h3 class="creator-name">Zilly Caesar Ibrahim</h3>
        <p class="creator-role">Program Studi Ilmu dan Teknologi Kelautan</p>
        <p class="creator-inst">Fakultas Perikanan dan Ilmu Kelautan &bull; IPB University</p>
        </div>
        </div>
        <div class="creator-tags">
        <span class="c-tag">Computer Vision (YOLOv11)</span>
        <span class="c-tag">Predictive Analytics (XGBoost)</span>
        <span class="c-tag">Smart Aquaculture Telemetry</span>
        </div>
        </div>
        """,
      unsafe_allow_html=True,
  )

# ==============================================================================
# HALAMAN 3: TUTORIAL PENGGUNAAN
# ==============================================================================
elif halaman == "Tutorial":
  st.markdown(
      '<div class="panel-title"><span class="panel-accent"></span>Panduan'
      " Operasional Penggunaan Aplikasi</div>",
      unsafe_allow_html=True,
  )

  t_col1, t_col2 = st.columns(2, gap="large")

  with t_col1:
    st.markdown(
        """
        <div class="doc-card">
            <div class="step-badge">LANGKAH 01</div>
            <div class="doc-title">Atur Parameter Kualitas Air di Dashboard Utama</div>
            <p class="doc-text">
                Pada bagian paling atas halaman <strong>Dashboard Utama</strong> (Panel 01), sesuaikan slider pembacaan kualitas air kolam saat ini:
            </p>
            <ul class="doc-list">
                <li><strong>Suhu Air (°C):</strong> Kisaran optimal budidaya nila berada pada 25.0 - 30.0 °C.</li>
                <li><strong>Derajat Keasaman (pH):</strong> Kisaran optimal berada pada 6.5 - 8.5.</li>
                <li><strong>Dissolved Oxygen / DO (mg/L):</strong> Batas aman minimal 4.0 mg/L. Nilai di bawah 3.5 mg/L memicu stres respirasi.</li>
                <li><strong>Kekeruhan / Turbidity (NTU):</strong> Tingkat kekeruhan perairan kolam.</li>
                <li><strong>Skor VSI H-1 (%):</strong> Persentase VSI dari pengamatan hari sebelumnya untuk menghitung tren lonjakan stres (Delta VSI).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="doc-card">
            <div class="step-badge">LANGKAH 02</div>
            <div class="doc-title">Unggah Citra atau Video Permukaan Kolam</div>
            <p class="doc-text">
                Pada <strong>Panel 02</strong> di Dashboard Utama, unggah file media kolam pada kotak unggah yang tersedia:
            </p>
            <ul class="doc-list">
                <li><strong>Format Didukung:</strong> Foto (JPG, JPEG, PNG) maupun rekaman video (MP4, AVI, MOV).</li>
                <li><strong>Sudut Pengambilan Gambar:</strong> Gunakan sudut pandang atas (top-down view) agar siluet punggung ikan dan riak mulut di permukaan terlihat jelas.</li>
                <li><strong>Kontrol Video:</strong> Jika mengunggah video, geser slider detik di bawah media untuk berpindah antar-frame waktu.</li>
                <li><strong>Confidence Threshold:</strong> Atur tingkat keyakinan deteksi pada Panel 01 (default 0.35) bila kondisi pencahayaan kolam beriak.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

  with t_col2:
    st.markdown(
        """
        <div class="doc-card">
            <div class="step-badge">LANGKAH 03</div>
            <div class="doc-title">Interpretasi Skor VSI &amp; Status Peringatan</div>
            <p class="doc-text">
                Sistem otomatis menghitung jumlah populasi tiap kelas dan menggabungkannya dengan data kualitas air untuk menghasilkan 3 tingkat status:
            </p>
            <ul class="doc-list">
                <li><strong>AMAN (Hijau):</strong> Risiko mortalitas di bawah 15%, DO optimal, dan tidak ditemukan ikan mengambang. Lanjutkan SOP pakan normal.</li>
                <li><strong>WASPADA (Kuning):</strong> Risiko mortalitas 15% - 34.9%, VSI mencapai 20% ke atas, atau DO turun di bawah 4.0 mg/L. Tambah aerasi dan kurangi pakan.</li>
                <li><strong>KRITIS (Merah):</strong> Risiko mortalitas mencapai 35% ke atas atau terdeteksi minimal 1 ekor ikan mati (dead_fish). Lakukan tindakan darurat segera sesuai SOP.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="doc-card">
            <div class="step-badge">LANGKAH 04</div>
            <div class="doc-title">Penyimpanan Database &amp; Pembaruan Model</div>
            <p class="doc-text">
                Gunakan <strong>Panel 04</strong> di bagian bawah Dashboard Utama untuk siklus pembelajaran berkelanjutan (Continuous Learning):
            </p>
            <ul class="doc-list">
                <li>Masukkan angka <strong>Mortalitas Aktual (%)</strong> hasil pengamatan riil kolam setelah 72 jam sebagai nilai ground-truth.</li>
                <li>Klik <strong>Simpan Data ke Database SQLite</strong> untuk merekam baris observasi baru.</li>
                <li>Klik <strong>Latih Ulang Model XGBoost Sekarang</strong> agar sistem menggabungkan data historis dengan data baru dan memperbarui bobot model prediksi secara otomatis.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
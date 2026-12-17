"""
Clean, modern medical web interface for Early Sepsis Prediction
using Grey Wolf Optimizer (GWO) and Random Forest.

Focused strictly on patient clinical inputs (the 11 GWO-selected features)
and real-time model prediction via the saved preprocessing pipeline and
GWO + Random Forest model in ./models/.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import streamlit as st

from src.prediction import SepsisPredictor

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("SEPSIS_MODELS_DIR", str(PROJECT_ROOT / "models")))

st.set_page_config(
    page_title="Sepsis AI | Early Sepsis Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Medical Navy / Teal / Soft Blue / White Styling
st.markdown(
    """
    <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(165deg, #F0F7FF 0%, #E6F2FF 45%, #F8FBFF 100%);
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            display: none;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        /* Top Navigation Bar */
        .top-navbar {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 0.85rem 1.5rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 4px 16px rgba(15, 41, 66, 0.06);
            margin-bottom: 1.25rem;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .brand-title {
            font-size: 1.32rem;
            font-weight: 800;
            color: #0F2942;
            letter-spacing: -0.01em;
        }
        .brand-title span {
            color: #0284C7;
        }
        .nav-links {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .nav-home {
            background: #EFF6FF;
            color: #1E3A8A;
            border: 1px solid #BFDBFE;
            padding: 0.4rem 1.05rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.92rem;
            text-decoration: none;
        }
        /* Hero Section */
        .hero-box {
            background: linear-gradient(135deg, #0F2942 0%, #1E3A8A 58%, #0284C7 100%);
            border-radius: 20px;
            padding: 2rem 2.4rem;
            box-shadow: 0 14px 32px rgba(15, 41, 66, 0.2);
            margin-bottom: 1.75rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            flex-wrap: wrap;
        }
        .hero-text {
            flex: 1 1 460px;
        }
        .hero-tagline {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(186, 230, 253, 0.45);
            color: #E0F2FE;
            font-size: 0.88rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.3rem 0.95rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }
        .hero-box h1.hero-heading {
            color: #FFFFFF !important;
            font-size: 2.35rem;
            font-weight: 800;
            margin: 0 0 0.65rem 0;
            line-height: 1.18;
        }
        .hero-desc {
            color: #E2E8F0;
            font-size: 1.06rem;
            line-height: 1.6;
            margin: 0;
            max-width: 560px;
        }
        .hero-art {
            flex: 0 0 auto;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        /* Panel Headers & Cards */
        .panel-header {
            background: #FFFFFF;
            border-left: 5px solid #0284C7;
            border-radius: 12px;
            padding: 0.85rem 1.15rem;
            box-shadow: 0 4px 12px rgba(15, 41, 66, 0.06);
            margin-bottom: 0.85rem;
        }
        .panel-header h3 {
            color: #0F2942;
            font-size: 1.15rem;
            font-weight: 800;
            margin: 0;
        }
        [data-testid="stForm"] {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 18px;
            padding: 1.35rem 1.4rem 1.45rem 1.4rem;
            box-shadow: 0 8px 24px rgba(15, 41, 66, 0.08);
        }
        div.stButton > button[kind="primaryFormSubmit"] {
            background: linear-gradient(90deg, #0F2942 0%, #1E3A8A 50%, #0284C7 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 12px;
            padding: 0.85rem 1.5rem;
            font-size: 1.1rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            box-shadow: 0 8px 20px rgba(2, 132, 199, 0.28);
            margin-top: 0.75rem;
        }
        .result-wrapper {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 18px;
            padding: 1.6rem;
            box-shadow: 0 8px 24px rgba(15, 41, 66, 0.08);
        }
        .result-placeholder {
            text-align: center;
            padding: 2.2rem 1rem;
            color: #475569;
        }
        .result-placeholder h4 {
            color: #0F2942;
            font-size: 1.18rem;
            margin: 0.8rem 0 0.45rem 0;
        }
        .status-box-risk {
            background: linear-gradient(135deg, #FEF2F2 0%, #FFF5F5 100%);
            border: 2px solid #F87171;
            border-radius: 16px;
            padding: 1.45rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .status-box-safe {
            background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF9 100%);
            border: 2px solid #34D399;
            border-radius: 16px;
            padding: 1.45rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .status-title-risk {
            color: #B91C1C;
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0.35rem 0;
        }
        .status-title-safe {
            color: #047857;
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0.35rem 0;
        }
        div[data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 1. Header: Sepsis AI logo on left + Simple Home navigation
st.markdown(
    """
    <div class="top-navbar" id="home">
        <div class="brand-wrap">
            <svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="40" height="40" rx="10" fill="url(#logoGrad)"/>
                <path d="M9 21H14.5L17.5 13L21.5 27L24.8 18L27 21H31" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
                <defs>
                    <linearGradient id="logoGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
                        <stop stop-color="#0F2942"/>
                        <stop offset="1" stop-color="#0284C7"/>
                    </linearGradient>
                </defs>
            </svg>
            <div class="brand-title">Sepsis <span>AI</span></div>
        </div>
        <div class="nav-links">
            <a class="nav-home" href="#home">Home</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Hero Section with Medical Illustration on the Right
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-text">
            <div class="hero-tagline">Detect. Predict. Save Lives.</div>
            <h1 class="hero-heading" style="color: #FFFFFF;">Early Sepsis Prediction</h1>
            <p class="hero-desc">
                An AI-powered system to predict the risk of developing sepsis in the future.
            </p>
        </div>
        <div class="hero-art">
            <svg width="210" height="150" viewBox="0 0 220 160" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect x="14" y="14" width="192" height="132" rx="18" fill="rgba(255,255,255,0.12)" stroke="rgba(186,230,253,0.45)" stroke-width="1.5"/>
                <circle cx="66" cy="64" r="28" fill="rgba(56,189,248,0.22)" stroke="#7DD3FC" stroke-width="2"/>
                <path d="M66 50V78M52 64H80" stroke="#FFFFFF" stroke-width="4.5" stroke-linecap="round"/>
                <rect x="110" y="42" width="76" height="10" rx="5" fill="rgba(255,255,255,0.85)"/>
                <rect x="110" y="60" width="56" height="8" rx="4" fill="rgba(186,230,253,0.65)"/>
                <rect x="110" y="75" width="66" height="8" rx="4" fill="rgba(186,230,253,0.45)"/>
                <path d="M30 118H64L76 100L90 132L104 106L116 122L126 118H190" stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="190" cy="118" r="4.5" fill="#7DD3FC"/>
            </svg>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not (MODELS_DIR / "models_metadata.joblib").exists():
    st.error(
        "Trained model files were not found in `./models/`. "
        "Please run `python download_data.py` and `python train.py` first."
    )
    st.stop()


@st.cache_resource
def load_predictor(models_dir_str: str, mtime_ns: int) -> SepsisPredictor:
    return SepsisPredictor(Path(models_dir_str))


meta_mtime_ns = (MODELS_DIR / "models_metadata.joblib").stat().st_mtime_ns
predictor = load_predictor(str(MODELS_DIR), meta_mtime_ns)
available_models = predictor.available_models()
model_name = (
    "GWO + Random Forest"
    if "GWO + Random Forest" in available_models
    else available_models[0]
)
medians = predictor.get_training_medians(model_name)
model_info = predictor.get_model_info(model_name)

# Exact 11 GWO-selected features in trained model order
FEATURE_META: Dict[str, tuple[str, str]] = {
    "DBP": ("💓", "Diastolic Blood Pressure (mmHg)"),
    "Resp": ("🫁", "Respiratory Rate (breaths/min)"),
    "pH": ("🧪", "Blood pH"),
    "AST": ("🧬", "AST (U/L)"),
    "BUN": ("🩺", "Blood Urea Nitrogen (mg/dL)"),
    "Chloride": ("⚗️", "Chloride (mmol/L)"),
    "Creatinine": ("🔬", "Creatinine (mg/dL)"),
    "Hct": ("🩸", "Hematocrit (%)"),
    "PTT": ("⏱️", "PTT (seconds)"),
    "WBC": ("🛡️", "White Blood Cell Count (10^3/µL)"),
    "Gender": ("👤", "Gender (0 = Female, 1 = Male)"),
}

selected_features = list(model_info["feature_names"])

# 3. Main Two-Column Prediction Section
left_col, right_col = st.columns([1.25, 1.0], gap="large")

clinical_inputs: Dict[str, Optional[float]] = {}
predict_clicked = False

with left_col:
    st.markdown(
        """
        <div class="panel-header">
            <h3>🩺 Patient Clinical Inputs</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("sepsis_prediction_form"):
        c1, c2 = st.columns(2)
        for idx, feat in enumerate(selected_features):
            icon, label = FEATURE_META.get(feat, ("🩺", feat))
            display_label = f"{icon} {label}"
            target = c1 if idx % 2 == 0 else c2

            with target:
                if feat in ("Gender", "Unit1", "Unit2"):
                    default_int = int(round(medians.get(feat, 0)))
                    choice = st.selectbox(
                        display_label,
                        options=[0, 1],
                        index=1 if default_int == 1 else 0,
                        key=f"inp_{feat}",
                    )
                    clinical_inputs[feat] = float(choice)
                else:
                    default_val = float(medians.get(feat, 0.0))
                    clinical_inputs[feat] = st.number_input(
                        display_label,
                        value=round(default_val, 2),
                        step=0.1,
                        key=f"inp_{feat}",
                    )

        predict_clicked = st.form_submit_button(
            "Predict Sepsis", type="primary", use_container_width=True
        )

with right_col:
    st.markdown(
        """
        <div class="panel-header">
            <h3>📋 Prediction Result</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if predict_clicked:
        result = predictor.predict(clinical_inputs, model_name=model_name)
        is_risk = result.risk_category == "High Risk"
        display_category = "Sepsis Risk" if is_risk else "No Sepsis Risk"

        if is_risk:
            st.markdown(
                f"""
                <div class="result-wrapper">
                    <div class="status-box-risk">
                        <div style="font-size: 2.3rem;">⚠️</div>
                        <div class="status-title-risk">{display_category}</div>
                        <div style="color: #7F1D1D; font-size: 0.96rem;">
                            Elevated risk of developing sepsis detected.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-wrapper">
                    <div class="status-box-safe">
                        <div style="font-size: 2.3rem;">✅</div>
                        <div class="status-title-safe">{display_category}</div>
                        <div style="color: #064E3B; font-size: 0.96rem;">
                            Clinical parameters are within low-risk range.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Predicted Sepsis Risk Probability", f"{result.probability * 100:.2f}%")
        with m2:
            st.metric("Risk Category", display_category)
    else:
        st.markdown(
            """
            <div class="result-wrapper">
                <div class="result-placeholder">
                    <div style="font-size: 2.8rem;">🩺</div>
                    <h4>Awaiting Patient Parameters</h4>
                    <p>
                        Enter the 11 clinical parameters on the left and click
                        <b>Predict Sepsis</b> to view the prediction result.
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

"""
ChurnIQ — Customer Churn Prediction & Retention Analytics System
Main Streamlit entry point configuring page shell, navigation, and shared session state.
"""

from __future__ import annotations

import streamlit as st

from config.config import APP_TITLE, APP_VERSION
from src.ui_helpers import init_session_state, load_custom_css, render_sidebar_status

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()
init_session_state()

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.25rem 0 0.75rem 0;">
            <div style="font-size: 1.25rem; font-weight: 800; color: #1E3A8A; letter-spacing: -0.02em;">
                ChurnIQ Analytics
            </div>
            <div style="font-size: 0.78rem; color: #64748B;">
                Enterprise Retention Platform · v{APP_VERSION}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = [
    st.Page("pages/1_Home_Dashboard.py", title="Home Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Data_Management.py", title="Data Management", icon=":material/database:"),
    st.Page("pages/3_Exploratory_Data_Analysis.py", title="Exploratory Data Analysis", icon=":material/analytics:"),
    st.Page("pages/4_Model_Training.py", title="Model Training", icon=":material/model_training:"),
    st.Page("pages/5_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/6_Churn_Prediction.py", title="Customer Churn Prediction", icon=":material/online_prediction:"),
    st.Page("pages/7_Risk_Analysis.py", title="Customer Risk Analysis", icon=":material/warning:"),
    st.Page("pages/8_Explainable_AI.py", title="Explainable AI", icon=":material/psychology:"),
    st.Page("pages/9_Retention_Recommendations.py", title="Retention Recommendations", icon=":material/loyalty:"),
    st.Page("pages/10_Business_Analytics.py", title="Business Analytics", icon=":material/trending_up:"),
    st.Page("pages/11_Prediction_History.py", title="Prediction History", icon=":material/history:"),
    st.Page("pages/12_Settings.py", title="Settings", icon=":material/settings:"),
]

pg = st.navigation(pages)
render_sidebar_status()
pg.run()

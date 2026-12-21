"""Smart E-Commerce Customer Intelligence - Streamlit application (entry point).
Run from the project root:   streamlit run app/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import streamlit as st                      # noqa: E402

from app_data import meta, models_ready          # noqa: E402
from theme import inject_css                 # noqa: E402

st.set_page_config(page_title="Smart E-Commerce Customer Intelligence", page_icon="🟣", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

pages = [
    st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/explorer.py", title="Data Explorer", icon="📊"),
    st.Page("views/predict.py", title="Predict a record", icon="🔮"),
    st.Page("views/batch.py", title="Batch prediction (CSV)", icon="📁"),
    st.Page("views/segments.py", title="Customer segments", icon="🧩"),
    st.Page("views/models.py", title="Model comparison", icon="🏆"),
    st.Page("views/bonus.py", title="Bonus lab", icon="🧪"),
    st.Page("views/help.py", title="Help & limitations", icon="ℹ️"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🟣 Customer Intelligence")
    st.caption("Olist Brazilian e-commerce · Benha National University · Advanced ML")
    if models_ready():
        st.success("Saved models loaded", icon="✅")
        for t in ("regression", "classification", "clustering"):
            st.caption(f"**{t.title()}** default: {meta(t)['selected_model']}")
    else:
        st.warning("Models not trained yet — see README.", icon="⚠️")
    st.divider()

nav.run()

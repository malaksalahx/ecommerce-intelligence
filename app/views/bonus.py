import pandas as pd
import plotly.express as px
import streamlit as st

from app_data import ROOT, dataset, require_models
from ecommerce_ml.drift import PSI_AMBER, PSI_RED, feature_drift, status
from theme import BAD, GOOD, MAGENTA, PURPLE, SEQ, WARN, style_fig

require_models()
B = ROOT / "bonus"
st.title("Bonus lab")
st.markdown("Four optional challenges are implemented with distinct evidence: **Explainable AI**, **Robustness testing**, "
            "**Model monitoring / data drift**, and **Dynamic decision threshold** (also live on the *Model comparison* and *Predict* pages).")

t1, t2, t3, t4 = st.tabs(["Explainable AI (SHAP)", "Robustness", "Drift monitoring", "Dynamic threshold"])


def imgs(folder, names, cols=2):
    cs = st.columns(cols)
    for i, n in enumerate(names):
        p = folder / n
        if p.exists():
            cs[i % cols].image(str(p), width="stretch")


with t1:
    st.markdown("Permutation-Shapley values for 500 test orders (model-agnostic, additive: efficiency error < 1e-14). "
                "Global importance, local explanations, stability across seeds, PDP agreement and a deletion test.")
    task = st.radio("Model", ["Regression · HistGB", "Classification · RandomForest"], horizontal=True)
    d = B / "xai" / ("out_reg" if task.startswith("Reg") else "out_cls")
    imgs(d / "figs", ["global_bar.png", "summary_dots.png", "local_cases.png", "dependence.png" if task.startswith("Reg") else "dependence_pdp.png",
                      "deletion.png", "state_effect.png"])
    lc = pd.read_csv(d / "local_cases.csv")
    st.markdown("**Local explanations of selected orders**")
    st.dataframe(lc, width="stretch", hide_index=True, height=260)
    if task.startswith("Cls"):
        st.info("About 46 % of total |SHAP| comes from delivery-performance features (delivery_days, delay_days, is_late): "
                "unhappy customers are mostly customers with slow or late deliveries.")
    else:
        st.info("Largest drivers: customer state, promised delivery time, purchase month and freight per item. SHAP and permutation importance agree (Spearman 0.88).")

with t2:
    st.markdown("Models were evaluated under controlled **missing values**, **noise** and **extreme inputs** at several severity levels "
                "(3 seeds each) and compared with clean inputs.")
    r = pd.read_csv(B / "robustness" / "robustness_summary_mean_sd.csv")
    task = st.radio("Task", ["regression", "classification"], horizontal=True, key="rt")
    metric = "RMSE_mean" if task == "regression" else "ROC_AUC_mean"
    d = r[r.task == task].dropna(subset=[metric])
    fig = px.line(d, x="level", y=metric, color="model", facet_col="scenario", markers=True, color_discrete_sequence=SEQ)
    fig.update_xaxes(matches=None)
    st.plotly_chart(style_fig(fig, 380, f"{metric.replace('_mean', '')} vs corruption level"), width="stretch")
    imgs(B / "robustness" / "figs", ["regression_robustness.png", "classification_robustness.png", "single_feature_missing.png",
                                     "classification_threshold_behaviour.png"])
    st.dataframe(r[r.task == task].round(4), width="stretch", hide_index=True, height=260)

with t3:
    st.markdown(f"Reference = 2017 orders; monitored = 2018-01…08. **Alert rules:** PSI ≥ {PSI_AMBER} amber, ≥ {PSI_RED} red per input feature; "
                "regression RMSE > +5 % amber / +10 % red; classification ROC-AUC −0.015 amber / −0.03 red; prediction-score PSI and flag-rate change.")
    task = st.radio("Task", ["regression", "classification"], horizontal=True, key="dt")
    al = pd.read_csv(B / "drift" / f"{task}_alerts.csv")
    st.dataframe(al, width="stretch", hide_index=True)
    imgs(B / "drift" / "figs", [f"{task}_monitoring.png", "psi_heatmaps.png", "injected_drift.png", "distributions.png"])
    st.markdown("#### Live check: compare any month with the 2017 reference")
    df = dataset(task)
    df = df.assign(ym=df.purchase_year * 100 + df.purchase_month)
    ref = df[(df.ym >= 201701) & (df.ym <= 201712)]
    months = sorted(df[df.ym >= 201801].ym.unique())
    ym = st.select_slider("Month (YYYYMM)", options=months, value=months[-1])
    cur = df[df.ym == ym]
    target = "delivery_days" if task == "regression" else "satisfaction_binary"
    feats = [c for c in df.columns if c not in (target, "ym", "purchase_year", "purchase_month")]
    fd = feature_drift(ref, cur, feats)
    fd["status"] = fd.psi.map(status)
    fig = px.bar(fd.sort_values("psi"), x="psi", y="feature", orientation="h", color="status",
                 color_discrete_map={"green": GOOD, "amber": WARN, "red": BAD})
    fig.add_vline(x=PSI_AMBER, line_dash="dot", line_color=WARN)
    fig.add_vline(x=PSI_RED, line_dash="dot", line_color=BAD)
    st.plotly_chart(style_fig(fig, 520, f"Input drift (PSI) — {ym} vs 2017 ({len(cur):,} orders)"), width="stretch")
    n_red = int((fd.status == "red").sum())
    (st.error if n_red else st.success)(f"{n_red} feature(s) in RED. A red alert means 'investigate / consider retraining', not automatic failure.")
    st.caption("The drift partly reflects Olist's growth and the incomplete tail of the data set (2018-09/10).")

with t4:
    st.markdown("The classification threshold can be changed interactively: **Predict a record** (slider next to the gauge) and "
                "**Model comparison → Dynamic decision threshold** (precision, recall, specificity, F1 and confusion matrix on the labelled test data).")
    html = B / "Dynamic decision threshold_ unhappy-customer alerts.html"
    if html.exists():
        st.iframe(html, height=700)

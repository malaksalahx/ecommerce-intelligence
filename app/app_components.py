"""Reusable charts / widgets used by several pages."""
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_data import MODELS_DIR_PATH, RESULTS_DIR, meta, model
from theme import BAD, GOOD, LAVENDER, MAGENTA, MUTED, PURPLE, SEQ, style_fig

SEGMENT_ADVICE = {
    "Repeat customers": "Small but valuable group: loyalty programme, early access, referral rewards.",
    "Large multi-item orders": "Big baskets and high freight: free-shipping thresholds, bundles, B2B-style offers.",
    "Higher-value single-order customers": "High spend, one order so far: best target for a second-purchase campaign.",
    "Recent low spenders": "Recently active, small baskets: cross-sell related products, build the habit.",
    "Inactive low spenders": "Long inactive, low spend: low-cost win-back (e-mail reminders) only.",
    "Recent high spenders": "Recently active with high spend: second-purchase and loyalty offers.",
    "Inactive customers": "Long since last order: win-back offers and re-engagement.",
}


def pca_for(model_name):
    stem = meta("clustering")["models"][model_name]["file"]
    return joblib.load(MODELS_DIR_PATH / "clustering" / f"pca2d_{stem}")


@st.cache_data(show_spinner=False)
def scatter_sample(model_name):
    stem = meta("clustering")["models"][model_name]["file"].replace(".joblib", "")
    return pd.read_csv(RESULTS_DIR / "clustering" / f"scatter_{stem}.csv")


@st.cache_data(show_spinner=False)
def profile_table(model_name):
    stem = meta("clustering")["models"][model_name]["file"].replace(".joblib", "")
    return pd.read_csv(RESULTS_DIR / "clustering" / f"profiles_{stem}.csv")


def segment_scatter(model_name, points=None, height=460):
    """2-D PCA map of a customer sample coloured by segment; `points` = DataFrame(pc1, pc2, label) for new records."""
    sc = scatter_sample(model_name)
    order = sc.groupby("segment").size().sort_values(ascending=False).index.tolist()
    fig = px.scatter(sc, x="pc1", y="pc2", color="segment", category_orders={"segment": order},
                     opacity=0.55, color_discrete_sequence=SEQ, hover_data=[c for c in sc.columns if c not in
                                                                          ("pc1", "pc2", "cluster", "segment")])
    fig.update_traces(marker=dict(size=5))
    if points is not None and len(points):
        fig.add_trace(go.Scatter(x=points.pc1, y=points.pc2, mode="markers+text", text=points.label,
                                 textposition="top center", name="new record(s)",
                                 marker=dict(size=16, color="white", symbol="star", line=dict(width=2, color=MAGENTA))))
    fig.update_layout(xaxis_title="Principal component 1", yaxis_title="Principal component 2",
                      legend_title_text="Segment")
    return style_fig(fig, height, "Customers on the first two principal components (6,000-customer sample)")


def project_points(model_name, clean_df, labels=None):
    mdl = model("clustering", model_name)
    cols = meta("clustering")["models"][model_name]["input_columns"]
    z = np.asarray(mdl[:-1].transform(clean_df[cols]))
    p = pca_for(model_name).transform(z)
    return pd.DataFrame({"pc1": p[:, 0], "pc2": p[:, 1],
                         "label": labels if labels is not None else [""] * len(p)})


def occlusion_chart(expl, unit, title, top=8):
    d = expl.head(top).iloc[::-1]
    colors = [MAGENTA if v > 0 else PURPLE for v in d.effect]
    labels = [f"{r.feature} = {r.your_value:.4g}" if isinstance(r.your_value, (int, float, np.floating, np.integer))
              else f"{r.feature} = {r.your_value}" for r in d.itertuples()]
    fig = go.Figure(go.Bar(x=d.effect, y=labels, orientation="h", marker_color=colors,
                           customdata=d.typical_value, hovertemplate="%{y}<br>effect %{x:+.3f} " + unit +
                           "<br>typical value %{customdata}<extra></extra>"))
    fig.update_layout(xaxis_title=f"change in prediction vs. a typical value ({unit})")
    return style_fig(fig, 340, title)


def gauge(prob, thr, title="Probability of a NEGATIVE review"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": " %", "font": {"size": 44}},
        title={"text": title, "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": PURPLE if prob < thr else MAGENTA},
               "bgcolor": "#140F22", "borderwidth": 0,
               "steps": [{"range": [0, thr * 100], "color": "rgba(52,211,153,.20)"},
                         {"range": [thr * 100, 100], "color": "rgba(248,113,113,.22)"}],
               "threshold": {"line": {"color": "white", "width": 3}, "value": thr * 100}}))
    return style_fig(fig, 270)

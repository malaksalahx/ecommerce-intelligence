import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram

from app_components import SEGMENT_ADVICE, profile_table, scatter_sample, segment_scatter
from app_data import RESULTS_DIR, meta, require_models, results_csv
from theme import LINE, MAGENTA, PURPLE, SEQ, kpi, style_fig

require_models()
st.title("Customer segments")
m = meta("clustering")
names = list(m["models"])
model_name = st.selectbox("Clustering model", names, index=names.index(m["selected_model"]),
                          format_func=lambda n: n + ("  ★ default" if n == m["selected_model"] else ""))
mm = m["models"][model_name]
st.caption(mm["description"] + " " + ("Cluster assignment of new records is supported (K-Means)."))

a, b, c, d = st.columns(4)
with a:
    kpi("Clusters (k)", mm["params"]["k"])
with b:
    kpi("Silhouette", f"{mm['scores']['silhouette']:.3f}", "10k fixed sample · higher is better")
with c:
    kpi("Davies–Bouldin", f"{mm['scores']['davies_bouldin']:.3f}", "lower is better")
with d:
    kpi("Calinski–Harabasz", f"{mm['scores']['calinski_harabasz']:,.0f}", "higher is better")
st.caption("Scores are computed in each model's own feature space and are not comparable between the two models.")

tab1, tab2, tab3, tab4 = st.tabs(["Profiles", "Map", "Choosing k & initialisation", "K-Means vs hierarchical vs DBSCAN"])

with tab1:
    prof = profile_table(model_name)
    cols = mm["input_columns"]
    a, b = st.columns([3, 2])
    with a:
        st.dataframe(prof.set_index("cluster")[["segment", "customers", "share_pct"] + cols], width="stretch")
    with b:
        fig = px.pie(prof, names="segment", values="customers", hole=.55, color_discrete_sequence=SEQ)
        st.plotly_chart(style_fig(fig, 320, "Segment sizes"), width="stretch")
    z = (prof.set_index("segment")[cols] - prof[cols].mean()) / prof[cols].std(ddof=0).replace(0, 1)
    fig = go.Figure()
    for i, (seg, r) in enumerate(z.iterrows()):
        fig.add_trace(go.Scatterpolar(r=list(r.values) + [r.values[0]], theta=cols + [cols[0]], name=seg,
                                      line=dict(color=SEQ[i % len(SEQ)]), fill="toself", opacity=.35))
    fig.update_layout(polar=dict(bgcolor="rgba(20,15,34,.6)", radialaxis=dict(gridcolor=LINE), angularaxis=dict(gridcolor=LINE)))
    st.plotly_chart(style_fig(fig, 460, "Segment profile (standardised segment means; 0 = average customer)"), width="stretch")
    st.markdown("#### Interpretation and suggested actions *(not tested)*")
    for seg in prof.segment:
        st.markdown(f"* **{seg}** — {SEGMENT_ADVICE.get(seg, '')}")

with tab2:
    st.plotly_chart(segment_scatter(model_name), width="stretch")
    ev = mm["pca_explained_variance"]
    st.caption(f"The two components show {sum(ev):.0%} of the variance of the model's scaled feature space.")

with tab3:
    k = results_csv("clustering/k_selection.csv")
    st.markdown("**Choice of k** (5-feature model feature space). Elbow = bend of the inertia curve; Silhouette higher is better; "
                "Davies–Bouldin lower is better; Calinski–Harabasz higher is better.")
    cc = st.columns(4)
    for col, (met, ttl) in zip(cc, [("inertia", "Elbow (inertia)"), ("silhouette", "Silhouette"),
                                    ("davies_bouldin", "Davies–Bouldin"), ("calinski_harabasz", "Calinski–Harabasz")]):
        fig = px.line(k, x="k", y=met, markers=True, color_discrete_sequence=[PURPLE])
        fig.add_vline(x=5, line_dash="dot", line_color=MAGENTA)
        col.plotly_chart(style_fig(fig, 280, ttl), width="stretch")
    st.caption("k = 5 has the lowest Davies–Bouldin, a Calinski–Harabasz practically tied with k = 6 and the most interpretable "
               "profiles; silhouette is highest at k = 3 but segments there are too coarse for marketing use.")
    e8 = results_csv("clustering/E08_init_comparison.csv")
    st.markdown("**E08 — random vs K-Means++ initialisation, 20 single-start runs each**")
    a, b = st.columns(2)
    fig = px.box(e8, x="init", y="inertia", color="init", points="all", color_discrete_sequence=SEQ)
    a.plotly_chart(style_fig(fig, 330, "Final inertia (lower is better)"), width="stretch")
    fig = px.box(e8, x="init", y="n_iter", color="init", points="all", color_discrete_sequence=SEQ)
    b.plotly_chart(style_fig(fig, 330, "Iterations to converge"), width="stretch")
    st.dataframe(e8.groupby("init").agg(inertia_mean=("inertia", "mean"), inertia_sd=("inertia", "std"),
                                         inertia_best=("inertia", "min"), iterations_mean=("n_iter", "mean"),
                                         time_mean_s=("time_s", "mean")).round(3), width="stretch")
    st.caption("K-Means++ converged in fewer iterations; on this data random starts reached an equal or slightly lower mean inertia, "
               "so K-Means++ shows no clear quality advantage. The final model uses K-Means++ with n_init = 10.")

with tab4:
    e9 = results_csv("clustering/E09_same_sample_comparison.csv")
    st.markdown("**E09 — same 5,000-customer sample and same scaled features.** Agglomerative clustering needs O(n²) memory, "
                "so a representative sample is used for all methods.")
    st.dataframe(e9.round(3), width="stretch", hide_index=True)
    st.warning("Complete, average and single linkage (and DBSCAN) put 88–97 % of customers in one cluster; their high Silhouette is "
               "misleading. Ward gives balanced clusters and agrees moderately with K-Means++ (ARI ≈ 0.56 on this sample).")
    Zl = np.load(RESULTS_DIR / "clustering" / "ward_linkage_1500.npy")
    dd = dendrogram(Zl, truncate_mode="lastp", p=30, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(dd["icoord"], dd["dcoord"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=PURPLE, width=1.6), hoverinfo="skip", showlegend=False))
    fig.update_layout(xaxis=dict(showticklabels=False, title="branches (truncated to 30 leaves; number of customers per leaf in the report)"),
                      yaxis_title="Ward merge distance")
    st.plotly_chart(style_fig(fig, 380, "Dendrogram — Ward linkage (1,500-customer sample)"), width="stretch")

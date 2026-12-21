import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app_components import project_points, segment_scatter
from app_data import ROOT, TASK_LABEL, meta, require_models, template_df, to_csv_bytes
from ecommerce_ml.predict import run_prediction
from theme import SEQ, kpi, style_fig

require_models()
st.title("Batch prediction from CSV")
st.caption("Upload a CSV → validation report → predictions → download. Column order and capitalisation do not matter.")

task = st.radio("Task", list(TASK_LABEL), format_func=TASK_LABEL.get, horizontal=True)
m = meta(task)
names = list(m["models"])
c1, c2 = st.columns([2, 2])
with c1:
    model_name = st.selectbox("Model", names, index=names.index(m["selected_model"]),
                              format_func=lambda n: n + ("  ★ default" if n == m["selected_model"] else ""))
thr = None
with c2:
    if task == "classification":
        thr = st.slider("Decision threshold", 0.05, 0.95, float(m["models"][model_name]["threshold_f1_opt"]), 0.01)

st.download_button("⬇️ Download CSV template", to_csv_bytes(template_df(task)), f"template_{task}.csv", "text/csv")

sample_dir = ROOT / "sample_inputs"
samples = sorted(p.name for p in sample_dir.glob(f"{task}_*.csv")) if sample_dir.exists() else []
up = st.file_uploader("Upload a CSV file", type=["csv", "txt"], help="Max 50 MB. Comma, semicolon or tab separated.")
use_sample = st.selectbox("…or try a bundled sample file", ["—"] + samples,
                          help="Includes files with missing values, unknown categories, invalid values, extremes and reordered columns.")

raw, source = None, None
try:
    if up is not None:
        source = up.name
        raw = pd.read_csv(up, sep=None, engine="python", encoding="utf-8-sig")
    elif use_sample != "—":
        source = use_sample
        raw = pd.read_csv(sample_dir / use_sample)
except UnicodeDecodeError:
    st.error("The file is not UTF-8 text. Save it as *CSV UTF-8* and try again.")
except pd.errors.EmptyDataError:
    st.error("The file is empty.")
except Exception as e:                                   # noqa: BLE001
    st.error(f"The file could not be read as a CSV table ({type(e).__name__}: {e}).")

if raw is None:
    st.info("Upload a file or pick a sample to start.")
    st.stop()

st.markdown(f"**{source}** — {len(raw):,} rows × {raw.shape[1]} columns")
with st.expander("Preview of the uploaded data"):
    st.dataframe(raw.head(50), width="stretch")

with st.spinner("Validating and predicting…"):
    v, pred = run_prediction(task, model_name, raw, thr)

for f in v.fatal:
    st.error(f)
for n in v.notes:
    st.info(n)
if pred is None:
    st.stop()

s = v.summary()
a, b, c, d = st.columns(4)
with a:
    kpi("Rows received", f"{s['rows']:,}")
with b:
    kpi("Predicted", f"{s['valid']:,}", f"{s['valid_with_warnings']:,} with warnings")
with c:
    kpi("Rejected", f"{s['rejected']:,}", "see reasons below")
with d:
    kpi("Model", model_name, TASK_LABEL[task])

issues = v.report[v.report.status != "ok"]
if len(issues):
    with st.expander(f"Validation report — {len(issues):,} row(s) with issues", expanded=s["rejected"] > 0):
        st.dataframe(issues, width="stretch", hide_index=True)

out = raw.copy().reset_index(drop=True)
out.insert(0, "row", range(1, len(out) + 1))
out = out.join(pred.reindex(range(len(out))))
out["validation_status"] = v.report.status.values
out["validation_notes"] = (v.report.errors + v.report.warnings.where(v.report.warnings == "", "  |  " + v.report.warnings)).values

st.subheader("Results")
shown = pd.concat([out[["row"]], pred.reindex(range(len(out)))], axis=1)
st.dataframe(out, width="stretch", hide_index=True, height=320)
st.download_button("⬇️ Download results (CSV)", to_csv_bytes(out), f"predictions_{task}.csv", "text/csv")

ok = pred.copy()
if task == "regression":
    fig = px.histogram(ok, x="predicted_delivery_days", nbins=40, color_discrete_sequence=[SEQ[0]])
    fig.update_layout(xaxis_title="predicted delivery days", yaxis_title="orders")
    st.plotly_chart(style_fig(fig, 340, "Distribution of predicted delivery times"), width="stretch")
elif task == "classification":
    vc = ok.predicted_satisfaction.value_counts().reset_index()
    vc.columns = ["prediction", "orders"]
    fig = px.bar(vc, x="prediction", y="orders", color="prediction",
                 color_discrete_map={"Negative": SEQ[1], "Positive": SEQ[0]})
    st.plotly_chart(style_fig(fig, 320, f"Predicted satisfaction at threshold {pred.threshold.iloc[0]:.2f}"), width="stretch")
    st.caption(f"{(ok.predicted_satisfaction == 'Negative').mean():.1%} of the predicted orders are flagged as at-risk.")
else:
    vc = ok.segment.value_counts().reset_index()
    vc.columns = ["segment", "customers"]
    a, b = st.columns(2)
    with a:
        st.plotly_chart(style_fig(px.pie(vc, names="segment", values="customers", hole=.5,
                                         color_discrete_sequence=SEQ), 360, "Segment mix of the uploaded customers"),
                        width="stretch")
    with b:
        if len(v.clean) <= 5000:
            pts = project_points(model_name, v.clean, ok.segment.values)
            fig = segment_scatter(model_name, pts.assign(label=""), 360)
            st.plotly_chart(fig, width="stretch")

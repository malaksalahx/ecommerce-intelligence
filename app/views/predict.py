import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_components import SEGMENT_ADVICE, gauge, occlusion_chart, profile_table, project_points, segment_scatter
from app_data import INPUT_SCHEMAS, TASK_LABEL, meta, require_models
from ecommerce_ml.predict import local_explanation, run_prediction
from theme import PURPLE, kpi, pill, style_fig

require_models()
st.title("Predict a single record")
st.caption("Fill in the form → the entries are validated → the saved pipeline and model produce the result. "
           "Hover over the (?) icons for field help.")

task = st.radio("What do you want to predict?", list(TASK_LABEL), format_func=TASK_LABEL.get, horizontal=True)
m = meta(task)
names = list(m["models"])
c1, c2 = st.columns([2, 3])
with c1:
    model_name = st.selectbox("Model", names, index=names.index(m["selected_model"]),
                              format_func=lambda n: n + ("  ★ default" if n == m["selected_model"] else "") +
                              ("  (advanced extension)" if m["models"][n].get("extension") else ""))
with c2:
    mm = m["models"][model_name]
    if task == "regression":
        st.caption(f"Test RMSE {mm['test']['RMSE']:.2f} d · MAE {mm['test']['MAE']:.2f} d · R² {mm['test']['R2']:.2f} · "
                   f"{mm['inference_ms_per_1000']:.1f} ms per 1,000 predictions")
    elif task == "classification":
        st.caption(f"Test ROC-AUC {mm['test_thr_050']['roc_auc']:.3f} · F1 @ its tuned threshold {mm['test_thr_opt']['f1']:.2f} "
                   f"· tuned threshold {mm['threshold_f1_opt']}")
    else:
        st.caption(mm["description"] + f"  Silhouette {mm['scores']['silhouette']:.2f}.")

schema = INPUT_SCHEMAS[task]
PURCHASE = {"purchase_year", "purchase_month", "purchase_dayofweek", "purchase_hour"}


def widget(col, spec, key):
    if spec["kind"] == "cat":
        lv = spec["levels"]
        return st.selectbox(spec["label"], lv, index=lv.index(spec["default"]), help=spec["help"], key=key)
    if spec["kind"] == "int":
        return st.number_input(spec["label"], min_value=int(spec["min"]), max_value=int(spec["max"]),
                               value=int(spec["default"]), step=1, help=spec["help"], key=key)
    hi = float(min(spec["max"], 1e7))
    return st.number_input(spec["label"], min_value=float(spec["min"]), max_value=hi, value=float(spec["default"]),
                           step=1.0, format="%.2f", help=spec["help"], key=key)


with st.form(f"form_{task}"):
    vals = {}
    if PURCHASE <= set(schema):
        a, b = st.columns(2)
        d = a.date_input("Purchase date", dt.date(2018, 5, 15), min_value=dt.date(2016, 1, 1),
                         max_value=dt.date(2035, 12, 31), help="Date the customer placed the order.")
        h = b.slider("Purchase hour", 0, 23, 14, help="Hour of the day (0-23).")
        vals.update(purchase_year=d.year, purchase_month=d.month, purchase_dayofweek=d.weekday(), purchase_hour=h)
    rest = [c for c in schema if c not in PURCHASE]
    cols = st.columns(3)
    for i, c in enumerate(rest):
        with cols[i % 3]:
            vals[c] = widget(c, schema[c], f"{task}_{c}")
    go_btn = st.form_submit_button("Predict", width="stretch")

state_key = f"last_{task}"
if go_btn:
    v, pred = run_prediction(task, model_name, pd.DataFrame([vals]))
    st.session_state[state_key] = {"vals": vals, "model": model_name}

if state_key in st.session_state and st.session_state[state_key]["model"] == model_name:
    vals = st.session_state[state_key]["vals"]
    v, pred = run_prediction(task, model_name, pd.DataFrame([vals]))
    st.divider()
    for f in v.fatal:
        st.error(f)
    rep = v.report.iloc[0] if len(v.report) else None
    if rep is not None and rep.errors:
        st.error("This record cannot be predicted: " + rep.errors.replace("; ", " • "))
    if rep is not None and rep.warnings:
        st.warning(rep.warnings.replace("; ", "\n\n"))
    if pred is not None and len(pred):
        row = v.clean.iloc[[0]]
        if task == "regression":
            p = float(pred.iloc[0, 0])
            est = float(vals["estimated_delivery_days"])
            mae = m["models"][model_name]["test"]["MAE"]
            a, b, c = st.columns(3)
            with a:
                st.markdown(f'<div class="kpi"><div class="l">Predicted delivery time</div><div class="big">{p:.1f} days</div>'
                            f'<div class="s">typical error ± {mae:.1f} days (test MAE)</div></div>', unsafe_allow_html=True)
            with b:
                kpi("Promised to the customer", f"{est:.1f} days", "estimated_delivery_days")
            with c:
                gap = est - p
                kpi("Expected vs promise", f"{abs(gap):.1f} days {'early' if gap >= 0 else 'LATE'}",
                    "model estimate − promise")
            if gap < 0:
                st.error("The model expects this order to arrive later than promised — consider a longer promise or priority handling.")
            base, ex = local_explanation("regression", model_name, row)
            st.plotly_chart(occlusion_chart(ex, "days", "Why this estimate? (effect of each input vs. a typical order)"),
                            width="stretch")
            st.caption("Occlusion explanation: each input is replaced by its training median/most frequent value and the change of the "
                       "prediction is shown. Positive = this order's value makes delivery slower. SHAP analysis: *Bonus lab*.")
        elif task == "classification":
            mm = m["models"][model_name]
            thr = st.slider("Decision threshold (alert when P(negative) ≥ threshold)", 0.05, 0.95,
                            float(mm["threshold_f1_opt"]), 0.01,
                            help="Lower = catch more unhappy customers but more false alarms. The default is the F1-optimal threshold chosen on validation data.")
            p = float(pred.prob_negative.iloc[0])
            a, b = st.columns([2, 3])
            with a:
                st.plotly_chart(gauge(p, thr), width="stretch")
            with b:
                neg = p >= thr
                st.markdown(f"#### Predicted satisfaction: {pill('NEGATIVE — at risk', 'bad') if neg else pill('POSITIVE', 'good')}",
                            unsafe_allow_html=True)
                st.metric("P(negative review)", f"{p:.1%}", help="Calibrated-ish score from the model.")
                st.metric("P(positive review)", f"{1 - p:.1%}")
                st.caption(f"Base rate of negative reviews in the data: 13.9 %. Threshold used: {thr:.2f}.")
                if neg:
                    st.info("Suggested action: proactive message / voucher from customer service before the review is written.")
            base, ex = local_explanation("classification", model_name, row)
            st.plotly_chart(occlusion_chart(ex, "probability", "Why this score? (effect of each input vs. a typical order)"),
                            width="stretch")
        else:
            seg = pred.segment.iloc[0]
            cid = int(pred.cluster.iloc[0])
            a, b = st.columns([2, 3])
            with a:
                st.markdown(f'<div class="kpi"><div class="l">Assigned segment</div><div class="big" style="font-size:1.8rem">{seg}</div>'
                            f'<div class="s">cluster id {cid} · {model_name}</div></div>', unsafe_allow_html=True)
                st.write("")
                st.info(SEGMENT_ADVICE.get(seg, "") + "  \n*(Suggested action — not tested.)*")
            with b:
                prof = profile_table(model_name)
                cols_ = m["models"][model_name]["input_columns"]
                cmp_ = pd.DataFrame({"this customer": row[cols_].iloc[0],
                                     f"segment average": prof[prof.cluster == cid][cols_].iloc[0],
                                     "all customers": pd.Series(m["train_stats"]).apply(lambda d: d.get("mean", None)).reindex(cols_)})
                st.dataframe(cmp_.round(2), width="stretch")
            pts = project_points(model_name, row, [seg])
            st.plotly_chart(segment_scatter(model_name, pts), width="stretch")

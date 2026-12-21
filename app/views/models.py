import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve)

from app_data import meta, require_models, results_csv, test_predictions
from theme import MAGENTA, PURPLE, SEQ, style_fig

require_models()
st.title("Model comparison")
st.caption("All models of a task use the same train/test split and the same 5 CV folds. Models were selected on validation (CV) results; "
           "the test set was used once for the numbers below.")


def slug(n):
    return re.sub(r"_+", "_", "".join(c if c.isalnum() else "_" for c in n)).strip("_").lower()


tabs = st.tabs(["Regression", "Classification", "Clustering"])

# ---------------------------------------------------------------- regression
with tabs[0]:
    m = meta("regression")
    rows = [{"model": n + (" ★" if n == m["selected_model"] else "") + (" (extra)" if v["extension"] else ""),
             "CV RMSE": v["cv"]["RMSE"], "CV R²": v["cv"]["R2"], "Test MAE": v["test"]["MAE"], "Test MSE": v["test"]["MSE"],
             "Test RMSE": v["test"]["RMSE"], "Test R²": v["test"]["R2"], "train s": v["train_time_s"],
             "inference ms/1000": v["inference_ms_per_1000"], "size KB": v["size_kb"]} for n, v in m["models"].items()]
    rows.append({"model": "Dummy (mean) baseline", "Test MAE": m["baseline_test"]["MAE"], "Test MSE": m["baseline_test"]["MSE"],
                 "Test RMSE": m["baseline_test"]["RMSE"], "Test R²": m["baseline_test"]["R2"]})
    df = pd.DataFrame(rows)
    st.dataframe(df.round(3), width="stretch", hide_index=True)
    fig = px.bar(df.dropna(subset=["Test RMSE"]), x="model", y=["Test RMSE", "Test MAE"], barmode="group", color_discrete_sequence=SEQ)
    st.plotly_chart(style_fig(fig, 340, "Test error in days (lower is better)"), width="stretch")
    names = list(m["models"])
    sel = st.selectbox("Inspect model", names, index=names.index(m["selected_model"]), key="rm")
    tp = test_predictions("regression")
    y, p = tp.y_true.values, tp[f"pred_{slug(sel)}"].values
    s = np.random.RandomState(0).choice(len(y), 4000, replace=False)
    a, b = st.columns(2)
    fig = px.scatter(x=y[s], y=p[s], opacity=.35, color_discrete_sequence=[PURPLE], labels={"x": "actual days", "y": "predicted days"})
    fig.add_shape(type="line", x0=0, y0=0, x1=60, y1=60, line=dict(color=MAGENTA, dash="dash"))
    fig.update_xaxes(range=[0, 60]); fig.update_yaxes(range=[0, 60])
    a.plotly_chart(style_fig(fig, 380, f"Predicted vs actual — {sel}"), width="stretch")
    res = y - p
    fig = px.scatter(x=p[s], y=res[s], opacity=.35, color_discrete_sequence=[PURPLE], labels={"x": "predicted days", "y": "residual (actual − predicted)"})
    fig.add_hline(y=0, line_color=MAGENTA, line_dash="dash")
    b.plotly_chart(style_fig(fig, 380, "Residuals vs predicted"), width="stretch")
    fig = px.histogram(x=res, nbins=80, color_discrete_sequence=[PURPLE], labels={"x": "residual (days)"})
    st.plotly_chart(style_fig(fig, 300, f"Residual distribution (skewness {pd.Series(res).skew():.1f}; 9% of orders are off by > 10 days)"), width="stretch")
    st.caption("Residuals are right-skewed: a minority of very late orders dominates RMSE; the models regress toward the mean for extreme orders.")
    with st.expander("Experiments E01–E07 (cross-validation results)"):
        for f, t in [("E01_regression_missing_values_simulation", "E01 · Missing values (5% MCAR injected)"),
                     ("E02_regression_outliers_cv", "E02 · Outliers"), ("E03_regression_scaling_cv", "E03 · Scaling"),
                     ("E04_regression_features_cv", "E04 · Features"), ("E05_regression_pca_cv", "E05 · PCA"),
                     ("E06_default_vs_tuned_cv", "E06 · Default vs tuned"), ("E07_decision_tree_vs_adaboost", "E07 · Decision Tree vs AdaBoost")]:
            d = results_csv(f"regression/{f}.csv")
            if d is not None:
                st.markdown(f"**{t}**")
                st.dataframe(d.round(4), width="stretch", hide_index=True)

# ---------------------------------------------------------------- classification
with tabs[1]:
    m = meta("classification")
    rows = []
    for n, v in m["models"].items():
        for tag, key in [("thr 0.50", "test_thr_050"), (f"thr {v['threshold_f1_opt']} (tuned)", "test_thr_opt")]:
            t = v[key]
            rows.append({"model": n + (" ★" if n == m["selected_model"] else "") + (" (extra)" if v["extension"] else ""), "threshold": tag,
                         "CV ROC-AUC": v["cv"]["roc_auc"], "Test ROC-AUC": t["roc_auc"], "PR-AUC": t["pr_auc"], "accuracy": t["accuracy"],
                         "precision": t["precision"], "recall": t["recall"], "specificity": t["specificity"], "F1": t["f1"],
                         "train s": v["train_time_s"], "inference ms/1000": v["inference_ms_per_1000"], "size KB": v["size_kb"]})
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
    st.caption("Positive class for the metrics = **Negative review** (minority, 13.9 %). Binary task → no averaging needed. Accuracy alone is misleading (always predicting Positive gives 86 %).")
    tp = test_predictions("classification")
    y = tp.y_true.values
    a, b = st.columns(2)
    f1, f2 = go.Figure(), go.Figure()
    for i, n in enumerate(m["models"]):
        p = tp[f"proba_{slug(n)}"].values
        fpr, tpr, _ = roc_curve(y, p)
        f1.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{n} ({roc_auc_score(y, p):.3f})", line=dict(color=SEQ[i])))
        pr, rc, _ = precision_recall_curve(y, p)
        f2.add_trace(go.Scatter(x=rc, y=pr, name=f"{n} (AP {average_precision_score(y, p):.3f})", line=dict(color=SEQ[i])))
    f1.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), name="chance"))
    f1.update_layout(xaxis_title="False positive rate (1 − specificity)", yaxis_title="True positive rate (recall)")
    f2.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    a.plotly_chart(style_fig(f1, 380, "ROC curves (test set)"), width="stretch")
    b.plotly_chart(style_fig(f2, 380, "Precision–recall curves (test set)"), width="stretch")

    st.subheader("Dynamic decision threshold")
    names = list(m["models"])
    sel = st.selectbox("Model", names, index=names.index(m["selected_model"]), key="cm")
    p = tp[f"proba_{slug(sel)}"].values
    thr = st.slider("Threshold", 0.05, 0.95, float(m["models"][sel]["threshold_f1_opt"]), 0.01, key="cthr")
    pred = (p >= thr).astype(int)
    tn, fp, fn, tpp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tpp / max(tpp + fp, 1); rec = tpp / max(tpp + fn, 1); spec = tn / (tn + fp); f1s = 2 * prec * rec / max(prec + rec, 1e-9)
    c = st.columns(5)
    for col, (l, v) in zip(c, [("Precision", prec), ("Recall", rec), ("Specificity", spec), ("F1", f1s), ("Accuracy", (tn + tpp) / len(y))]):
        col.metric(l, f"{v:.1%}")
    a, b = st.columns(2)
    cm = np.array([[tn, fp], [fn, tpp]])
    fig = px.imshow(cm, text_auto=",d", x=["Positive", "Negative"], y=["Positive", "Negative"], color_continuous_scale="purples",
                    labels=dict(x="predicted", y="actual", color="orders"))
    a.plotly_chart(style_fig(fig, 340, f"Confusion matrix — {sel} @ {thr:.2f}"), width="stretch")
    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    sw = []
    for t in ts:
        pr_ = (p >= t).astype(int); a_, b_, c_, d_ = confusion_matrix(y, pr_, labels=[0, 1]).ravel()
        pc = d_ / max(d_ + b_, 1); rc = d_ / max(d_ + c_, 1)
        sw.append({"threshold": t, "precision": pc, "recall": rc, "specificity": a_ / (a_ + b_), "F1": 2 * pc * rc / max(pc + rc, 1e-9)})
    sw = pd.DataFrame(sw).melt("threshold", var_name="metric")
    fig = px.line(sw, x="threshold", y="value", color="metric", color_discrete_sequence=SEQ)
    fig.add_vline(x=thr, line_dash="dot", line_color="white")
    b.plotly_chart(style_fig(fig, 340, "Metrics vs threshold"), width="stretch")
    st.caption("Lowering the threshold catches more unhappy customers (recall ↑) at the price of more false alarms (precision, specificity ↓). The right value is a business decision (cost of a missed unhappy customer vs cost of a voucher).")
    with st.expander("Experiments E01–E07 (5-fold stratified CV)"):
        d = results_csv("classification/E01_E05_tidy.csv")
        st.markdown("**E01–E05 · one factor at a time, two probe models**")
        st.dataframe(d.round(4), width="stretch", hide_index=True)
        from app_data import ROOT
        for f, t in [("E06_default_vs_tuned", "E06 · Default vs tuned"), ("E07_tree_vs_adaboost", "E07 · Decision Tree vs AdaBoost (paired folds)")]:
            x = pd.read_csv(ROOT / "results" / "classification" / "tables" / f"{f}.csv")
            x = x.loc[:, ~x.columns.str.startswith("Unnamed")]
            st.markdown(f"**{t}**")
            st.dataframe(x.round(4), width="stretch", hide_index=True)

# ---------------------------------------------------------------- clustering
with tabs[2]:
    m = meta("clustering")
    rows = [{"model": n + (" ★" if n == m["selected_model"] else ""), "k": v["params"]["k"], "features": ", ".join(v["input_columns"]),
             **{k.replace("_", " "): val for k, val in v["scores"].items()}, "iterations": v["n_iter"], "train s": v["train_time_s"], "size KB": v["size_kb"]}
            for n, v in m["models"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
    st.info("The two K-Means models live in different feature spaces, so their scores cannot be ranked against each other. "
            "The default uses all five behavioural features. See *Customer segments* for k-selection, E08 and E09.")

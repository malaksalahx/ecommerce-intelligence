import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_data import dataset, orders, require_models, results_csv
from theme import MAGENTA, PURPLE, SEQ, style_fig

require_models()
st.title("Data explorer")
st.caption("Each chart answers one question. Use the filters to slice the 99,441-order table.")

df = orders()
with st.sidebar:
    st.markdown("#### Explorer filters")
    yrs = st.multiselect("Purchase year", sorted(df.year.unique()), default=sorted(df.year.unique()))
    sts = st.multiselect("States (empty = all)", sorted(df.customer_state.unique()))
f = df[df.year.isin(yrs)]
if sts:
    f = f[f.customer_state.isin(sts)]
st.markdown(f"**{len(f):,} orders selected** · {f.customer_state.nunique()} states")
dl = f[f.delivery_status != "not delivered"]

t1, t2, t3, t4, t5 = st.tabs(["Orders & revenue", "Delivery & satisfaction", "Relationships", "Before vs after preprocessing", "Datasets"])

with t1:
    a, b = st.columns(2)
    mo = f.groupby("purchase_month").agg(orders=("item_count", "size"), revenue=("total_price", "sum")).reset_index()
    a.plotly_chart(style_fig(px.line(mo, x="purchase_month", y="orders", markers=True, color_discrete_sequence=[PURPLE],
                                     labels={"purchase_month": "month", "orders": "orders"}), 360, "Q: How did monthly order volume evolve? (line)"), width="stretch")
    fig = px.area(mo, x="purchase_month", y="revenue", color_discrete_sequence=[MAGENTA], labels={"purchase_month": "month", "revenue": "product revenue (BRL)"})
    b.plotly_chart(style_fig(fig, 360, "Q: How did monthly product revenue evolve? (area)"), width="stretch")
    a, b = st.columns(2)
    stt = f.groupby("customer_state").agg(orders=("item_count", "size"), revenue=("total_price", "sum"), aov=("total_price", "mean")).reset_index()
    top = stt.nlargest(10, "orders")
    a.plotly_chart(style_fig(px.bar(top.sort_values("orders"), x="orders", y="customer_state", orientation="h", color_discrete_sequence=[PURPLE]),
                             360, "Q: Which states generate most orders? (bar)"), width="stretch")
    pay = f.main_payment_type.value_counts().reset_index()
    pay.columns = ["payment", "orders"]
    b.plotly_chart(style_fig(px.pie(pay, names="payment", values="orders", hole=.5, color_discrete_sequence=SEQ), 360,
                             "Q: Which payment methods do customers use? (pie)"), width="stretch")
    top10 = stt.nlargest(10, "revenue")
    fig = px.scatter(top10, x="orders", y="revenue", size="aov", color="customer_state", text="customer_state", size_max=55, color_discrete_sequence=SEQ)
    fig.update_traces(textposition="top center")
    st.plotly_chart(style_fig(fig, 420, "Q: How do volume, revenue and average order value compare across the top-10 states? (bubble = avg order value)"), width="stretch")

with t2:
    a, b = st.columns(2)
    d = dl[dl.delivery_days.between(0, 60)]
    a.plotly_chart(style_fig(px.histogram(d, x="delivery_days", nbins=60, color_discrete_sequence=[PURPLE], labels={"delivery_days": "delivery days"}),
                             360, "Q: How long do deliveries take? (histogram, ≤ 60 d)"), width="stretch")
    b.plotly_chart(style_fig(px.box(d, x="delivery_status", y="delivery_days", color="delivery_status", color_discrete_sequence=SEQ, points=False),
                             360, "Q: How does duration differ for late vs on-time orders? (box)"), width="stretch")
    a, b = st.columns(2)
    late = dl.groupby("customer_state").delivery_status.apply(lambda s: (s == "late").mean() * 100).reset_index(name="late_rate_pct")
    cnt = dl.groupby("customer_state").size().rename("n").reset_index()
    late = late.merge(cnt)
    late = late[late.n >= 100].nlargest(12, "late_rate_pct")
    a.plotly_chart(style_fig(px.bar(late.sort_values("late_rate_pct"), x="late_rate_pct", y="customer_state", orientation="h",
                                    color_discrete_sequence=[MAGENTA], labels={"late_rate_pct": "late deliveries (%)"}), 360,
                             "Q: Which states have the highest late-delivery rate? (≥100 orders)"), width="stretch")
    rv = dl.dropna(subset=["review_score"]).groupby("delivery_status").review_score.mean().reset_index()
    b.plotly_chart(style_fig(px.bar(rv, x="delivery_status", y="review_score", color="delivery_status", color_discrete_sequence=SEQ,
                                    labels={"review_score": "mean review score"}), 360, "Q: Does late delivery lower the review score?"), width="stretch")
    st.info("Late orders receive a mean review of ≈2.6 vs ≈4.3 for on-time orders — delivery reliability is the strongest signal for satisfaction.")
    gm = dl.dropna(subset=["review_score"]).assign(s=lambda x: x.review_score.astype(int)).groupby("s").size().reset_index(name="orders")
    st.plotly_chart(style_fig(px.bar(gm, x="s", y="orders", color_discrete_sequence=[PURPLE], labels={"s": "review score"}), 300,
                              "Q: How are review scores distributed? (target construction: 1–2 Negative, 4–5 Positive, 3 excluded)"), width="stretch")

with t3:
    smp = f[(f.total_price < 1500) & (f.total_freight < 200)].sample(min(6000, len(f)), random_state=1)
    fig = px.scatter(smp, x="total_price", y="total_freight", opacity=.35, color_discrete_sequence=[PURPLE])
    k, c0 = np.polyfit(smp.total_price, smp.total_freight, 1)
    xs = np.array([smp.total_price.min(), smp.total_price.max()])
    fig.add_trace(go.Scatter(x=xs, y=k * xs + c0, mode="lines", name="linear fit", line=dict(color=MAGENTA)))
    st.plotly_chart(style_fig(fig, 400, "Q: Is freight related to order value? (scatter, price<1500 & freight<200)"), width="stretch")
    reg = dataset("regression")
    num = reg.select_dtypes("number")
    corr = num.corr()
    fig = px.imshow(corr, color_continuous_scale="purples", zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(style_fig(fig, 560, "Q: Which regression features correlate with delivery_days? (Pearson)"), width="stretch")
    c = corr["delivery_days"].drop("delivery_days").sort_values(key=abs, ascending=False).head(6).round(3)
    st.caption("Strongest linear correlates of delivery_days: " + ", ".join(f"{k} ({v:+.2f})" for k, v in c.items()))

with t4:
    st.markdown("**Effect of the preprocessing decisions** (regression and classification datasets)")
    a, b = st.columns(2)
    reg = dataset("regression")
    col = a.selectbox("Numeric column", ["total_price", "total_freight", "approval_time_minutes", "estimated_delivery_days", "freight_to_price_ratio", "delivery_days"])
    s = reg[col]
    q1, q3 = s.quantile([.25, .75]); hi = q3 + 1.5 * (q3 - q1)
    view = b.radio("View", ["Raw", "IQR-capped (Q3+1.5·IQR)", "log1p"], horizontal=True)
    x = s if view == "Raw" else (s.clip(upper=hi) if view.startswith("IQR") else np.log1p(s))
    fig = px.histogram(x, nbins=70, color_discrete_sequence=[PURPLE])
    fig.update_layout(showlegend=False, xaxis_title=f"{col} ({view})")
    st.plotly_chart(style_fig(fig, 340, f"{col}: {view}"), width="stretch")
    st.caption(f"{(s > hi).mean():.1%} of rows exceed the IQR bound {hi:,.1f}; they are valid observations (large baskets, long approvals), so the final models keep them (E02: capping did not help the models that matter).")
    sizes = pd.DataFrame({"stage": ["Integrated orders", "Regression dataset (delivered, valid dates)", "Classification dataset (delivered, review 1-2/4-5)", "Clustering dataset (customers, delivered)"],
                          "rows": [99441, 96462, 87793, 93358]})
    st.plotly_chart(style_fig(px.bar(sizes, x="rows", y="stage", orientation="h", color_discrete_sequence=[PURPLE], text="rows"), 300,
                              "Dataset size through the cleaning steps"), width="stretch")
    st.markdown("**Missing values (E01, classification target dataset)**")
    st.dataframe(pd.DataFrame({"Strategy": ["Imputation (median)", "Row deletion"], "Rows kept": [87793, 87792], "Missing left": [0, 0],
                               "Positive": [75565, 75565], "Negative": [12228, 12227]}), hide_index=True, width="stretch")
    e2 = results_csv("regression/E02_regression_outliers_cv.csv")
    if e2 is not None:
        st.markdown("**E02 outliers (regression, CV)**")
        st.dataframe(e2.round(4), hide_index=True, width="stretch")

with t5:
    name = st.selectbox("Dataset", ["regression", "classification", "clustering"])
    d = dataset(name)
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(d):,}"); b.metric("Columns", d.shape[1]); c.metric("Missing cells", int(d.isna().sum().sum()))
    st.dataframe(d.describe(include="all").T.round(3), width="stretch")
    st.dataframe(d.head(100), width="stretch")

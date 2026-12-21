import streamlit as st

from app_data import dataset, meta, require_models
from theme import kpi, pill

require_models()
mr, mc, mk = meta("regression"), meta("classification"), meta("clustering")
sr, sc = mr["models"][mr["selected_model"]], mc["models"][mc["selected_model"]]
sk = mk["models"][mk["selected_model"]]

st.title("Smart E-Commerce Customer Intelligence")
st.markdown("##### One system to **estimate delivery time**, **flag unhappy customers** and **segment buyers** — built on the "
            "Olist Brazilian e-commerce data (99,441 orders, 2016-2018).")

c = st.columns(4)
with c[0]:
    kpi("Orders analysed", "99,441", "9 raw tables integrated")
with c[1]:
    kpi("Delivery-time error (MAE)", f"{sr['test']['MAE']:.2f} days", f"{mr['selected_model']} · R² {sr['test']['R2']:.2f}")
with c[2]:
    kpi("Unhappy-customer ROC-AUC", f"{sc['test_thr_050']['roc_auc']:.3f}", f"{mc['selected_model']} · recall {sc['test_thr_opt']['recall']:.0%} @ thr {sc['threshold_f1_opt']}")
with c[3]:
    kpi("Customer segments", f"{sk['params']['k']}", f"Silhouette {sk['scores']['silhouette']:.2f}")

st.write("")
left, right = st.columns([3, 2])
with left:
    st.subheader("Problem & value")
    st.markdown("""
Marketplace operators lose customers when parcels arrive late and cannot see who is likely to be unhappy or which
customers deserve which treatment. This application turns the order history into three decision aids:

* **Operations / logistics** – realistic delivery-time estimate per order, to set promises and spot risky routes.
* **Customer service** – probability that a customer will leave a *negative* review right after delivery, with an adjustable alert threshold.
* **Marketing / CRM** – five behavioural customer segments with profiles, for win-back, loyalty and up-sell actions.

**Intended users:** operations managers, customer-experience teams and marketers — no programming needed: enter one record or upload a CSV.
""")
with right:
    st.subheader("Workflow")
    st.markdown("""
<div class="card">
<b>1.</b> New data (form or CSV)<br>
<b>2.</b> Input validation (types, ranges, unknown categories)<br>
<b>3.</b> Saved preprocessing pipeline<br>
<b>4.</b> Trained model (you choose which)<br>
<b>5.</b> Prediction / analysis<br>
<b>6.</b> Results, explanations, CSV export
</div>""", unsafe_allow_html=True)

st.subheader("The three tasks")
t1, t2, t3 = st.columns(3)
with t1:
    st.markdown(f"""<div class="card">{pill("Regression")}<h4>Delivery duration</h4>
<b>Target:</b> <code>delivery_days</code><br><b>Prediction time:</b> when the order is placed and approved.<br>
<b>Features:</b> purchase date/time, approval time, promised delivery, basket size, price, freight, sellers, state.<br>
<b>Rows:</b> {len(dataset('regression')):,}<br><b>Selected:</b> {mr['selected_model']}</div>""", unsafe_allow_html=True)
with t2:
    st.markdown(f"""<div class="card">{pill("Classification")}<h4>Customer satisfaction</h4>
<b>Target:</b> <code>satisfaction_binary</code> (Negative = review 1-2, Positive = 4-5; score 3 excluded)<br>
<b>Prediction time:</b> after delivery, before the review.<br>
<b>Features:</b> order, payment and delivery-performance information (no review data).<br>
<b>Rows:</b> {len(dataset('classification')):,} · 13.9 % negative<br><b>Selected:</b> {mc['selected_model']}</div>""", unsafe_allow_html=True)
with t3:
    st.markdown(f"""<div class="card">{pill("Clustering")}<h4>Customer segmentation</h4>
<b>Target:</b> none (unsupervised)<br><b>Unit:</b> one row per customer (delivered orders).<br>
<b>Features:</b> recency, frequency, spending, freight and items per order (ID never used).<br>
<b>Customers:</b> {len(dataset('clustering')):,}<br><b>Selected:</b> {mk['selected_model']}</div>""", unsafe_allow_html=True)

st.subheader("Data source")
st.markdown("""
**Olist Brazilian E-Commerce Public Dataset** (Kaggle, `olistbr/brazilian-ecommerce`): nine relational tables (orders, items, payments,
reviews, customers, sellers, products, geolocation, category translation) released by Olist. The dataset is published for
research under a Creative Commons licence (CC BY-NC-SA 4.0 on the Kaggle page) — confirm the terms on the
original download page before any redistribution. No confidential data is used.
""")
with st.expander("Known limitations (short)"):
    st.markdown("Associations, not causes · 2016-2018 Brazil only · delivery-time R² ≈ 0.36 · satisfaction model works only after delivery · "
                "customer segments overlap (Silhouette ≈ 0.32). Details on the *Help & limitations* page.")

import pandas as pd
import streamlit as st

from app_data import INPUT_SCHEMAS, TASK_LABEL, meta, require_models, template_df, to_csv_bytes

require_models()
st.title("Help & limitations")

st.subheader("How the system works")
st.markdown("""
**New data → input validation → saved preprocessing pipeline → trained model → prediction / analysis → results**

Every model is stored as one scikit-learn `Pipeline` (feature engineering, imputation, encoding, scaling and the
estimator). The app loads the saved `.joblib` files; nothing is re-trained when the app starts.
""")

st.subheader("What the validator does with your data")
st.markdown("""
| Situation | Behaviour |
|---|---|
| Columns in a different order, different capitalisation, spaces instead of `_` | Handled automatically |
| Extra / unknown columns | Ignored, with a note |
| A required column is missing | **Error** listing the missing columns (download the template to see the layout) |
| Empty cell | Filled with the **training median** (numbers) or **most frequent value** (categories); flagged as a warning |
| Text where a number is expected (e.g. `abc`), a month of 13, a negative price, unique products > items | **That row is rejected** with a precise reason; other rows are still predicted |
| Unknown category (e.g. state `XX`, payment `crypto`) | Warning; the encoder treats it as "other" (all-zero one-hot) |
| Extreme value outside the 99.9 % range of the training data | Warning "prediction may be unreliable"; the prediction is still returned |
""")

st.subheader("Expected input columns")
task = st.selectbox("Task", list(TASK_LABEL), format_func=TASK_LABEL.get)
rows = []
for c, s in INPUT_SCHEMAS[task].items():
    rng = ", ".join(s["levels"][:6]) + ("…" if len(s["levels"]) > 6 else "") if s["kind"] == "cat" else f"{s['min']:g} – {s['max']:g}"
    rows.append({"column": c, "type": s["kind"], "allowed values / range": rng, "meaning": s["help"]})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
if task != "clustering":
    st.caption("Derived automatically (you can leave them out): is_weekend, avg_item_price, avg_freight_per_item, "
               "products_per_seller, freight_to_price_ratio" +
               (", is_late, delay_days, is_multi_item_order, is_multi_seller_order, has_multiple_payments"
                if task == "classification" else "") + ".")
st.download_button("⬇️ CSV template", to_csv_bytes(template_df(task)), f"template_{task}.csv", "text/csv")

st.subheader("Limitations")
st.markdown("""
* **Data period:** orders from 2016-2018 in Brazil (Olist). Predictions for other periods or markets are extrapolations.
* **Regression** explains only about 36 % of the variance of delivery time (test R² 0.36, MAE ≈ 4.7 days): delivery depends on
  carrier, distance and weather, which are not in the data. Use the output as an estimate, not a guarantee.
* **Classification** predicts *after delivery, before the review*. It cannot be used before delivery (ROC-AUC falls from ≈0.76 to ≈0.65).
  Only ≈14 % of reviews are negative, so precision and recall are traded off with the decision threshold.
* **Clustering** has Silhouette ≈ 0.32: segments overlap. About 97 % of customers ordered once, so `frequency` varies little.
  Segment names are interpretations, and suggested actions have not been tested.
* Explanations in this app are associations, not causal effects.
""")

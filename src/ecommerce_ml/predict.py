"""Prediction helpers used by the app, the tests and the API-style scripts."""
import numpy as np
import pandas as pd

from .config import INPUT_SCHEMAS
from .registry import load_metadata, load_model
from .validation import validate_input


def predict_regression(model_name, clean: pd.DataFrame) -> pd.DataFrame:
    model = load_model("regression", model_name)
    pred = np.clip(model.predict(clean), 0, None)
    return pd.DataFrame({"predicted_delivery_days": pred.round(2)}, index=clean.index)


def classify(proba, threshold):
    return np.where(np.asarray(proba) >= threshold, "Negative", "Positive")


def predict_classification(model_name, clean: pd.DataFrame, threshold=None) -> pd.DataFrame:
    meta = load_metadata("classification")
    model = load_model("classification", model_name)
    thr = meta["models"][model_name]["threshold_f1_opt"] if threshold is None else threshold
    proba = model.predict_proba(clean)[:, 1]
    return pd.DataFrame({"prob_negative": proba.round(4), "prob_positive": (1 - proba).round(4),
                         "threshold": thr, "predicted_satisfaction": classify(proba, thr)}, index=clean.index)


def predict_clustering(model_name, clean: pd.DataFrame) -> pd.DataFrame:
    meta = load_metadata("clustering")
    model = load_model("clustering", model_name)
    cols = meta["models"][model_name]["input_columns"]
    ids = model.predict(clean[cols])
    names = meta["models"][model_name]["segment_names"]
    return pd.DataFrame({"cluster": ids, "segment": [names[str(i)] for i in ids]}, index=clean.index)


def run_prediction(task, model_name, df_raw, threshold=None):
    """Full workflow: new data -> validation -> saved pipeline -> prediction. Returns (validation, results_df)."""
    meta = load_metadata(task)
    needed = meta["models"][model_name].get("input_columns") if task == "clustering" else None
    v = validate_input(df_raw, task, meta["train_stats"], needed=needed)
    if not v.ok:
        return v, None
    if task == "regression":
        pred = predict_regression(model_name, v.clean)
    elif task == "classification":
        pred = predict_classification(model_name, v.clean, threshold)
    else:
        cols = meta["models"][model_name]["input_columns"]
        v.clean = v.clean[cols] if set(cols) <= set(v.clean.columns) else v.clean
        pred = predict_clustering(model_name, v.clean)
    return v, pred


def _rederive(alt, task, est=None):
    """Recompute derived columns after one raw input of a validated record has been replaced."""
    if task in ("regression", "classification"):
        alt["avg_item_price"] = alt.total_price / alt.item_count
        alt["avg_freight_per_item"] = alt.total_freight / alt.item_count
        alt["products_per_seller"] = alt.item_count / alt.unique_sellers
        alt["freight_to_price_ratio"] = alt.total_freight / alt.total_price
        alt["is_weekend"] = alt.purchase_dayofweek.isin([5, 6]).astype(int)
    if task == "classification":
        if est is not None:
            alt["delay_days"] = alt["delivery_days"] - est
        alt["is_late"] = (alt.delay_days > 0).astype(int)
        alt["is_multi_item_order"] = (alt.item_count > 1).astype(int)
        alt["is_multi_seller_order"] = (alt.unique_sellers > 1).astype(int)
        alt["has_multiple_payments"] = (alt.payment_records > 1).astype(int)
    return alt


def local_explanation(task, model_name, row: pd.DataFrame):
    """Model-agnostic occlusion explanation for ONE validated record (task = regression | classification):
    each raw input is replaced by its training median / most frequent value and the change in the model output is
    reported (positive effect = the actual value pushes the prediction up). A cheap, local companion to the SHAP
    analysis in the bonus package."""
    meta = load_metadata(task)
    st = meta["train_stats"]
    schema = INPUT_SCHEMAS[task]
    model = load_model(task, model_name)

    def score(frame):
        if task == "regression":
            return float(np.clip(model.predict(frame), 0, None)[0])
        return float(model.predict_proba(frame)[:, 1][0])

    base = score(row)
    est0 = float(row["delivery_days"].iloc[0] - row["delay_days"].iloc[0]) if task == "classification" else None
    rows = []
    for col, spec in schema.items():
        if task == "classification" and col == "estimated_delivery_days":
            value, typical = est0, st[col]["median"]
            alt = _rederive(row.copy(), task, est=typical)
        elif col in row.columns:
            value = row[col].iloc[0]
            typical = st[col]["mode"] if spec["kind"] == "cat" else st[col]["median"]
            alt = row.copy()
            alt[col] = typical
            alt = _rederive(alt, task, est=est0)
        else:
            continue
        rows.append({"feature": col, "your_value": value, "typical_value": typical, "effect": base - score(alt)})
    out = pd.DataFrame(rows)
    out["abs_effect"] = out.effect.abs()
    return base, out.sort_values("abs_effect", ascending=False).drop(columns="abs_effect").reset_index(drop=True)

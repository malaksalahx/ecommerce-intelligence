"""Cached data/model loaders shared by all pages."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ecommerce_ml import registry                                    # noqa: E402
from ecommerce_ml.config import DATA_DIR, INPUT_SCHEMAS, MODELS_DIR, RESULTS_DIR, TASKS  # noqa: E402

MODELS_DIR_PATH = MODELS_DIR

TASK_LABEL = {"regression": "Delivery time (regression)", "classification": "Customer satisfaction (classification)",
              "clustering": "Customer segments (clustering)"}


def models_ready():
    return all(registry.is_trained(t) for t in TASKS)


@st.cache_data(show_spinner=False)
def meta(task):
    return registry.load_metadata(task)


@st.cache_resource(show_spinner="Loading saved model…")
def model(task, name):
    return registry.load_model(task, name)


@st.cache_data(show_spinner="Loading dataset…")
def dataset(task):
    return pd.read_csv(DATA_DIR / TASKS[task]["dataset"])


@st.cache_data(show_spinner="Loading test-set predictions…")
def test_predictions(task):
    return pd.read_csv(RESULTS_DIR / task / "test_predictions.csv.gz")


@st.cache_data(show_spinner=False)
def results_csv(rel):
    p = RESULTS_DIR / rel
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner="Loading orders…")
def orders():
    """Quality-checked order table (one row per order) with the few columns the dashboards need."""
    cols = ["order_status", "order_purchase_timestamp", "order_delivered_customer_date",
            "order_estimated_delivery_date", "customer_state", "item_count", "total_price", "total_freight",
            "payment_value", "payment_installments", "main_payment_type", "review_score", "delivery_days"]
    df = pd.read_csv(ROOT / "data" / "processed" / "orders_quality_checked.csv", usecols=cols,
                     parse_dates=["order_purchase_timestamp", "order_delivered_customer_date",
                                  "order_estimated_delivery_date"])
    df["purchase_month"] = df.order_purchase_timestamp.dt.to_period("M").dt.to_timestamp()
    df["year"] = df.order_purchase_timestamp.dt.year
    ok = df.order_delivered_customer_date.notna()
    df["delay_days"] = (df.order_delivered_customer_date - df.order_estimated_delivery_date).dt.total_seconds() / 86400
    df["delivery_status"] = np.where(~ok, "not delivered",
                                     np.where(df.delay_days > 0, "late", "on time / early"))
    return df


def template_df(task, n=3):
    """A few valid example rows (schema defaults, slightly varied) - used for the downloadable CSV template."""
    schema = INPUT_SCHEMAS[task]
    st_ = meta(task)["train_stats"]
    rows = []
    for i in range(n):
        r = {}
        for c, s in schema.items():
            if s["kind"] == "cat":
                lv = s["levels"]
                r[c] = s["default"] if i == 0 else lv[(i * 3) % len(lv)]
            else:
                v = st_[c]["median"] * (1 + 0.6 * i) if s["kind"] == "float" else s["default"] + (i if c in
                    ("item_count", "frequency", "payment_installments") else 0)
                v = min(max(v, s["min"]), s["max"])
                r[c] = round(v, 2) if s["kind"] == "float" else int(round(v))
        rows.append(r)
    df = pd.DataFrame(rows)
    if task in ("regression", "classification"):
        df["unique_products"] = np.minimum(df["unique_products"], df["item_count"])
        df["unique_sellers"] = np.minimum(df["unique_sellers"], df["item_count"])
    return df


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def require_models():
    if not models_ready():
        st.error("Trained models were not found in `models/`. Run `python scripts/train_models.py all` once "
                 "(about 3 minutes) and restart the app. See README.md.")
        st.stop()

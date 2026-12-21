"""Central configuration: paths, schemas and business constants shared by training and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "model_datasets"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SEED = 42

# ---------------------------------------------------------------- shared lookups
BRAZIL_STATES = ["AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA", "PB", "PE",
                 "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO"]
PAYMENT_TYPES = ["credit_card", "boleto", "voucher", "debit_card"]
REGION = {**{s: "North" for s in "AC AP AM PA RO RR TO".split()},
          **{s: "Northeast" for s in "AL BA CE MA PB PE PI RN SE".split()},
          **{s: "Central-West" for s in "DF GO MT MS".split()},
          **{s: "Southeast" for s in "ES MG RJ SP".split()},
          **{s: "South" for s in "PR RS SC".split()}}

# ---------------------------------------------------------------- task definitions
TASKS = {
    "regression": {
        "title": "Delivery-time regression",
        "target": "delivery_days",
        "dataset": "regression_dataset.csv",
        "split": "regression_split_indices.csv",
    },
    "classification": {
        "title": "Customer-satisfaction classification",
        "target": "satisfaction_binary",
        "dataset": "classification_dataset.csv",
        "split": "classification_split_indices.csv",
    },
    "clustering": {
        "title": "Customer segmentation",
        "target": None,
        "dataset": "clustering_dataset_original.csv",
        "split": None,
    },
}

# ---------------------------------------------------------------- input schemas
# Each entry: dtype ('int'|'float'|'cat'), hard limits (min/max, inclusive) that define a *valid* record,
# optional human label/help used by the app. Values outside hard limits make a row invalid (rejected);
# values outside the observed training range only raise a warning.
def _num(label, kind, lo, hi, default, help_="", step=None):
    return {"label": label, "kind": kind, "min": lo, "max": hi, "default": default, "help": help_, "step": step}

PURCHASE_COMMON = {
    "purchase_year": _num("Purchase year", "int", 2016, 2035, 2018, "Calendar year of the order (training data: 2016-2018)."),
    "purchase_month": _num("Purchase month", "int", 1, 12, 6, "1 = January ... 12 = December."),
    "purchase_dayofweek": _num("Purchase day of week", "int", 0, 6, 2, "0 = Monday ... 6 = Sunday."),
    "purchase_hour": _num("Purchase hour", "int", 0, 23, 14, "Hour of the day (0-23)."),
}
ORDER_COMMON = {
    "item_count": _num("Number of items", "int", 1, 500, 1, "Items in the order."),
    "total_price": _num("Total product value", "float", 0.01, 1_000_000, 90.0, "Sum of product prices (BRL)."),
    "total_freight": _num("Total freight", "float", 0.0, 100_000, 18.0, "Shipping cost of the order (BRL)."),
    "unique_products": _num("Distinct products", "int", 1, 500, 1, "Number of different products."),
    "unique_sellers": _num("Distinct sellers", "int", 1, 100, 1, "Number of different sellers."),
}
CATEGORICAL = {
    "customer_state": {"label": "Customer state (UF)", "kind": "cat", "levels": BRAZIL_STATES, "default": "SP",
                       "help": "Two-letter Brazilian state code."},
}

REGRESSION_INPUTS = {
    **PURCHASE_COMMON,
    "approval_time_minutes": _num("Approval time (min)", "float", 0.0, 1_000_000, 20.0,
                                  "Minutes between purchase and payment approval."),
    "estimated_delivery_days": _num("Estimated delivery (days)", "float", 0.01, 400, 23.0,
                                    "Delivery promise shown to the customer, in days."),
    **ORDER_COMMON,
    **CATEGORICAL,
}
CLASSIFICATION_INPUTS = {
    **PURCHASE_COMMON,
    **ORDER_COMMON,
    "payment_value": _num("Payment value", "float", 0.01, 1_000_000, 110.0, "Total paid (BRL)."),
    "payment_installments": _num("Installments", "int", 0, 60, 2, "Number of instalments."),
    "payment_records": _num("Payment records", "int", 1, 100, 1, "Number of payment lines."),
    "payment_types": _num("Distinct payment types", "int", 1, 10, 1, "Different payment methods used."),
    "main_payment_type": {"label": "Main payment type", "kind": "cat", "levels": PAYMENT_TYPES,
                          "default": "credit_card", "help": "Main payment method."},
    "delivery_days": _num("Actual delivery (days)", "float", 0.01, 500, 10.0,
                          "Days from purchase to delivery (known after delivery)."),
    "estimated_delivery_days": _num("Estimated delivery (days)", "float", 0.01, 400, 23.0,
                                    "Promised delivery time in days (used to derive delay)."),
    **CATEGORICAL,
}
CLUSTERING_INPUTS = {
    "recency": _num("Recency (days)", "float", 0.0, 5000, 240.0, "Days since the last order."),
    "frequency": _num("Orders (frequency)", "int", 1, 500, 1, "Number of orders."),
    "monetary": _num("Total spending", "float", 0.0, 1_000_000, 110.0, "Total value of the orders (BRL)."),
    "avg_freight_per_order": _num("Avg freight / order", "float", 0.0, 100_000, 20.0, "Average freight per order (BRL)."),
    "avg_items_per_order": _num("Avg items / order", "float", 1.0, 500, 1.0, "Average number of items per order."),
}
INPUT_SCHEMAS = {"regression": REGRESSION_INPUTS, "classification": CLASSIFICATION_INPUTS,
                 "clustering": CLUSTERING_INPUTS}

# Columns that the user may omit because they are derived automatically (name -> description)
DERIVED_COLUMNS = {
    "regression": ["is_weekend", "avg_item_price", "avg_freight_per_item", "products_per_seller", "freight_to_price_ratio"],
    "classification": ["is_weekend", "avg_item_price", "avg_freight_per_item", "products_per_seller",
                       "freight_to_price_ratio", "is_multi_item_order", "is_multi_seller_order", "has_multiple_payments",
                       "delay_days", "is_late"],
    "clustering": [],
}

# Column order expected by the trained pipelines (matches the *_dataset.csv files without the target)
MODEL_COLUMNS = {
    "regression": ["purchase_year", "purchase_month", "purchase_dayofweek", "purchase_hour", "is_weekend",
                   "approval_time_minutes", "estimated_delivery_days", "item_count", "total_price", "total_freight",
                   "unique_products", "unique_sellers", "avg_item_price", "avg_freight_per_item",
                   "products_per_seller", "freight_to_price_ratio", "customer_state"],
    "classification": ["purchase_year", "purchase_month", "purchase_dayofweek", "purchase_hour", "is_weekend",
                       "item_count", "total_price", "total_freight", "unique_products", "unique_sellers",
                       "avg_item_price", "avg_freight_per_item", "products_per_seller", "freight_to_price_ratio",
                       "is_multi_item_order", "is_multi_seller_order", "payment_value", "payment_installments",
                       "payment_records", "payment_types", "main_payment_type", "has_multiple_payments",
                       "delivery_days", "delay_days", "is_late", "customer_state"],
    "clustering": ["recency", "frequency", "monetary", "avg_freight_per_order", "avg_items_per_order"],
}

import numpy as np
import pandas as pd
import pytest

from ecommerce_ml.registry import load_metadata
from ecommerce_ml.validation import validate_input

ROW = dict(purchase_year=2018, purchase_month=5, purchase_dayofweek=2, purchase_hour=14, approval_time_minutes=20,
           estimated_delivery_days=23, item_count=1, total_price=90, total_freight=18, unique_products=1,
           unique_sellers=1, customer_state="SP")


@pytest.fixture(scope="module")
def stats():
    return load_metadata("regression")["train_stats"]


def run(rows, stats, task="regression"):
    return validate_input(pd.DataFrame(rows), task, stats)


def test_valid_row_passes(stats):
    v = run([ROW], stats)
    assert v.ok and v.report.status.iloc[0] == "ok" and v.clean.shape == (1, 17)


def test_reordered_and_mixed_case_columns(stats):
    d = pd.DataFrame([ROW])[list(ROW)[::-1]]
    d.columns = [c.upper() for c in d.columns]
    assert validate_input(d, "regression", stats).ok


def test_missing_cell_imputed_with_warning(stats):
    v = run([{**ROW, "approval_time_minutes": np.nan}], stats)
    assert v.ok and "training median" in v.report.warnings.iloc[0]


def test_text_in_numeric_rejected_but_other_rows_survive(stats):
    v = run([ROW, {**ROW, "total_price": "abc"}], stats)
    assert v.summary()["rejected"] == 1 and len(v.clean) == 1
    assert "not a number" in v.report.errors.iloc[1]


@pytest.mark.parametrize("col,val", [("purchase_month", 13), ("total_price", -5), ("purchase_hour", 24), ("item_count", 1.5)])
def test_impossible_values_rejected(stats, col, val):
    assert run([{**ROW, col: val}], stats).report.status.iloc[0] == "rejected"


def test_unique_products_cannot_exceed_items(stats):
    assert run([{**ROW, "unique_products": 3}], stats).report.status.iloc[0] == "rejected"


def test_unknown_category_is_warning_not_error(stats):
    v = run([{**ROW, "customer_state": "XX"}], stats)
    assert v.ok and "unknown category" in v.report.warnings.iloc[0]


def test_extreme_value_warns(stats):
    v = run([{**ROW, "total_price": 90000}], stats)
    assert v.ok and "extreme" in v.report.warnings.iloc[0]


def test_missing_required_column_is_fatal_with_names(stats):
    v = validate_input(pd.DataFrame([ROW]).drop(columns=["total_price"]), "regression", stats)
    assert v.fatal and "total_price" in v.fatal[0]


def test_empty_frame(stats):
    assert validate_input(pd.DataFrame(), "regression", stats).fatal


def test_target_column_ignored_for_regression(stats):
    v = run([{**ROW, "delivery_days": 99}], stats)
    assert v.ok and "delivery_days" not in v.clean.columns

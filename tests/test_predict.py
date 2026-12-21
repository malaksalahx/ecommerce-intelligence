from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecommerce_ml.config import DATA_DIR, TASKS
from ecommerce_ml.predict import local_explanation, run_prediction
from ecommerce_ml.registry import default_model, load_metadata, load_model, model_names

SAMPLES = Path(__file__).resolve().parents[1] / "sample_inputs"


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_every_model_loads_and_predicts_valid_sample(task):
    d = pd.read_csv(SAMPLES / f"{task}_valid.csv")
    for name in model_names(task):
        v, p = run_prediction(task, name, d)
        assert p is not None and len(p) == len(d) and not p.isna().any().any()


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_messy_sample_gives_partial_results_not_crash(task):
    d = pd.read_csv(SAMPLES / f"{task}_messy.csv")
    v, p = run_prediction(task, default_model(task), d)
    s = v.summary()
    assert 0 < s["valid"] < s["rows"] and s["rejected"] > 0 and len(p) == s["valid"]


def test_regression_saved_model_reproduces_reported_test_metrics():
    df = pd.read_csv(DATA_DIR / "regression_dataset.csv")
    sp = pd.read_csv(DATA_DIR / "regression_split_indices.csv")
    te = df.iloc[sp.loc[sp.split == "test", "row_index"].values]
    m = load_model("regression", "HistGB")
    rmse = float(np.sqrt(np.mean((te.delivery_days - m.predict(te.drop(columns="delivery_days"))) ** 2)))
    assert rmse == pytest.approx(load_metadata("regression")["models"]["HistGB"]["test"]["RMSE"], rel=1e-6)
    assert rmse < 7.6


def test_classification_probabilities_valid_and_beat_chance():
    df = pd.read_csv(DATA_DIR / "classification_dataset.csv")
    sp = pd.read_csv(DATA_DIR / "classification_split_indices.csv")
    te = df.iloc[sp.loc[sp.split == "test", "row_index"].values]
    p = load_model("classification", "LogisticRegression").predict_proba(te.drop(columns="satisfaction_binary"))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(te.satisfaction_binary == "Negative", p) > 0.74


def test_threshold_changes_label_not_probability():
    d = pd.read_csv(SAMPLES / "classification_valid.csv")
    _, lo = run_prediction("classification", "RandomForest", d, threshold=0.05)
    _, hi = run_prediction("classification", "RandomForest", d, threshold=0.95)
    assert (lo.prob_negative == hi.prob_negative).all()
    assert (lo.predicted_satisfaction == "Negative").sum() >= (hi.predicted_satisfaction == "Negative").sum()


def test_unseen_state_does_not_break_pipeline():
    d = pd.read_csv(SAMPLES / "regression_valid.csv").head(3)
    d["customer_state"] = "ZZ"
    v, p = run_prediction("regression", "HistGB", d)
    assert len(p) == 3


def test_local_explanation_runs():
    d = pd.read_csv(SAMPLES / "classification_valid.csv").head(1)
    v, _ = run_prediction("classification", "RandomForest", d)
    base, ex = local_explanation("classification", "RandomForest", v.clean)
    assert 0 <= base <= 1 and len(ex) >= 10


def test_clustering_never_uses_identifier():
    for m in load_metadata("clustering")["models"].values():
        assert "customer_unique_id" not in m["input_columns"]


def test_no_target_leakage_in_model_inputs():
    from ecommerce_ml.config import MODEL_COLUMNS
    assert "delivery_days" not in MODEL_COLUMNS["regression"]
    assert not [c for c in MODEL_COLUMNS["classification"] if "review" in c or c == "satisfaction_binary"]

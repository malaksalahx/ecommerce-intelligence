"""Custom scikit-learn transformers. All learned state is created in ``fit`` (training data only),
so they are safe to use inside cross-validation and are re-used unchanged at inference time."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import REGION

# ------------------------------------------------------------------ regression
REG_DERIVED = ["avg_item_price", "avg_freight_per_item", "products_per_seller", "freight_to_price_ratio"]
REG_CAP_COLS = ["approval_time_minutes", "estimated_delivery_days", "total_price", "total_freight",
                "avg_item_price", "avg_freight_per_item", "freight_to_price_ratio"]
REG_CAT_COLS = ("customer_state", "region")


class FeatureSet(BaseEstimator, TransformerMixin):
    """Regression feature sets. original = 12 raw predictors + state | provided = the 17 predictors of
    regression_dataset.csv | plus = provided + engineered features (cyclical time, logs, region, freight share)."""

    def __init__(self, mode="provided"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.mode == "original":
            X = X.drop(columns=REG_DERIVED)
        elif self.mode == "plus":
            X["region"] = X.customer_state.map(REGION).fillna("Other")
            for name, col, period in [("month", "purchase_month", 12), ("hour", "purchase_hour", 24),
                                      ("dow", "purchase_dayofweek", 7)]:
                X[f"{name}_sin"] = np.sin(2 * np.pi * X[col] / period)
                X[f"{name}_cos"] = np.cos(2 * np.pi * X[col] / period)
            X["log_total_price"] = np.log1p(X.total_price)
            X["log_total_freight"] = np.log1p(X.total_freight)
            X["log_approval_time"] = np.log1p(X.approval_time_minutes)
            share = X.total_freight / (X.total_price + X.total_freight)
            X["freight_share"] = share.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            X["is_multi_item"] = (X.item_count > 1).astype(int)
        return X


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Regression outlier treatment (experiment E02). Bounds are learned in fit() = training fold only.
    iqr: cap at Q3 + 1.5*IQR | winsor: clip to the 1st/99th percentile | none: untouched."""

    def __init__(self, mode="none"):
        self.mode = mode

    def fit(self, X, y=None):
        self.bounds_ = {}
        if self.mode != "none":
            for c in REG_CAP_COLS:
                if c in X.columns:
                    s = X[c].dropna()
                    if self.mode == "iqr":
                        q1, q3 = s.quantile([.25, .75])
                        self.bounds_[c] = (-np.inf, q3 + 1.5 * (q3 - q1))
                    else:
                        self.bounds_[c] = tuple(s.quantile([.01, .99]))
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


def reg_cat_cols(X):
    return [c for c in X.columns if c in REG_CAT_COLS]


def reg_num_cols(X):
    return [c for c in X.columns if c not in REG_CAT_COLS]


# ------------------------------------------------------------------ classification
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """mode='original' -> unchanged; mode='engineered' -> adds domain features (no target information used)."""

    def __init__(self, mode="original"):
        self.mode = mode

    def fit(self, X, y=None):
        self.columns_ = list(self.transform(X.iloc[:5]).columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)

    def transform(self, X):
        X = X.copy()
        if self.mode == "engineered":
            est = X["delivery_days"] - X["delay_days"]
            X["estimated_delivery_days"] = est
            X["delay_ratio"] = X["delay_days"] / est.clip(lower=1)
            X["log_total_price"] = np.log1p(X["total_price"])
            X["log_total_freight"] = np.log1p(X["total_freight"])
            X["log_payment_value"] = np.log1p(X["payment_value"])
            X["payment_per_installment"] = X["payment_value"] / X["payment_installments"].clip(lower=1)
            X["freight_share"] = X["total_freight"] / (X["total_price"] + X["total_freight"]).clip(lower=0.01)
        return X


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorise to [Q1 - k*IQR, Q3 + k*IQR] using bounds learned on the training data only (binary and
    zero-IQR columns are skipped)."""

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        binary = np.array([len(np.unique(c[~np.isnan(c)])) <= 2 for c in X.T])
        skip = binary | (iqr == 0)
        self.lower_ = np.where(skip, -np.inf, q1 - self.factor * iqr)
        self.upper_ = np.where(skip, np.inf, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# ------------------------------------------------------------------ clustering
class UpperIQRCapper(BaseEstimator, TransformerMixin):
    """Caps the listed columns at Q3 + factor*IQR (bounds learned in fit). Customers are never removed."""

    def __init__(self, columns=("recency", "monetary", "avg_freight_per_order"), factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.upper_ = {}
        for c in self.columns:
            q1, q3 = X[c].quantile([.25, .75])
            self.upper_[c] = float(q3 + self.factor * (q3 - q1))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, hi in self.upper_.items():
            X[c] = X[c].clip(upper=hi)
        return X

"""Factory functions for the full preprocessing + model pipelines that are trained, saved and re-used by the app."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from .config import SEED
from .transformers import (FeatureEngineer, FeatureSet, IQRCapper, OutlierCapper, UpperIQRCapper, reg_cat_cols,
                           reg_num_cols)


def make_regression_pipeline(model, scaler="none"):
    """FeatureSet('plus') -> (no capping, chosen in E02) -> [scaler] + one-hot -> model.
    Chosen configuration from experiments E01-E05 (see report): engineered features, no scaling for tree
    models, no PCA. Ridge uses standardisation because the penalty is scale-sensitive."""
    num = StandardScaler() if scaler == "standard" else "passthrough"
    pre = ColumnTransformer([("num", num, reg_num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), reg_cat_cols)])
    return Pipeline([("fs", FeatureSet("plus")), ("cap", OutlierCapper("none")), ("pre", pre), ("model", model)])


def build_classification_pipeline(clf, impute="median", outlier="none", scaling="standard", features="original",
                                  select_k=None, pca=None):
    """Median imputation + standardisation (numeric) and most-frequent imputation + one-hot (categorical).
    The optional arguments reproduce the E01-E05 experiment variants (kNN imputation, IQR capping, min-max scaling,
    engineered features, SelectKBest, PCA); the deployed models use the defaults chosen by those experiments."""
    imp = KNNImputer(n_neighbors=5) if impute == "knn" else SimpleImputer(strategy=impute)
    num_steps = [("imputer", imp)]
    if outlier == "iqr":
        num_steps.append(("capper", IQRCapper(1.5)))
    if scaling == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaling == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer(
        [("num", Pipeline(num_steps), make_column_selector(dtype_include=np.number)),
         ("cat", cat, make_column_selector(dtype_exclude=np.number))],
        verbose_feature_names_out=False)
    steps = [("fe", FeatureEngineer(features)), ("prep", prep)]
    if select_k:
        steps.append(("select", SelectKBest(f_classif, k=select_k)))
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def build_cluster_original(k=5, init="k-means++", n_init=10, seed=SEED):
    """IQR-capping (recency, monetary, freight) -> StandardScaler -> K-Means (5 behavioural features)."""
    return Pipeline([("cap", UpperIQRCapper()), ("scale", StandardScaler()),
                     ("kmeans", KMeans(k, init=init, n_init=n_init, random_state=seed))])


def build_cluster_rfm(k=4, seed=SEED):
    """RFM model: recency standardised; frequency and monetary log1p-transformed then standardised."""
    prep = ColumnTransformer([
        ("recency", StandardScaler(), ["recency"]),
        ("skewed", Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]),
         ["frequency", "monetary"])])
    return Pipeline([("prep", prep), ("kmeans", KMeans(k, init="k-means++", n_init=10, random_state=seed))])

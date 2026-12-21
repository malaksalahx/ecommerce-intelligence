#!/usr/bin/env python
"""Reproducible training of the three deployed model families (regression, classification, clustering).

The hyper-parameters below are the ones selected on the *development* data by GridSearchCV / RandomizedSearchCV
in the notebooks (Regression/, Classification/, evaluation/). This script refits each selected configuration on the
development rows of the fixed train/test split, evaluates ONCE on the untouched test rows, and saves

    models/<task>/<model>.joblib            full pipeline (preprocessing + estimator)  -> loaded by the app
    models/<task>/runs/<model>.json         metrics, timings, size
    results/<task>/test_predictions.csv.gz  test-set predictions used by the app's comparison pages
    models/<task>/metadata.json             (stage `finalize`) everything the app needs

Usage
    python scripts/train_models.py regression
    python scripts/train_models.py classification [--only AdaBoost]
    python scripts/train_models.py clustering
    python scripts/train_models.py finalize
    python scripts/train_models.py all
"""
import argparse
import io
import json
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from sklearn.dummy import DummyRegressor                                         # noqa: E402
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, HistGradientBoostingRegressor,  # noqa: E402
                              RandomForestClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge       # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor              # noqa: E402

from ecommerce_ml.config import (DATA_DIR, INPUT_SCHEMAS, MODELS_DIR, RESULTS_DIR, SEED, TASKS)  # noqa: E402
from ecommerce_ml.pipelines import (build_classification_pipeline, build_cluster_original,       # noqa: E402
                                    build_cluster_rfm, make_regression_pipeline)

VERSIONS = {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__}


def slug(name):
    return re.sub(r"_+", "_", "".join(ch if ch.isalnum() else "_" for ch in name)).strip("_").lower()


def size_kb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=0)
    return buf.tell() / 1024


def timed_predict(fn, X, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(X)
        ts.append(time.perf_counter() - t0)
    return out, 1e6 * float(np.median(ts)) / len(X)       # ms per 1000 rows


def train_stats(df, schema, extra_numeric=()):
    """Per-input statistics learned on development data: used for imputation, extreme-value warnings, local explanations."""
    st = {}
    for col, spec in schema.items():
        s = df[col]
        if spec["kind"] == "cat":
            st[col] = {"mode": str(s.mode().iloc[0]), "levels": s.value_counts().to_dict()}
        else:
            st[col] = {"median": float(s.median()), "mean": float(s.mean()), "std": float(s.std()),
                       "min": float(s.min()), "max": float(s.max()),
                       "q001": float(s.quantile(.001)), "q999": float(s.quantile(.999))}
    for col in extra_numeric:
        s = df[col]
        st[col] = {"median": float(s.median()), "mean": float(s.mean()), "std": float(s.std()),
                   "min": float(s.min()), "max": float(s.max()), "q001": float(s.quantile(.001)),
                   "q999": float(s.quantile(.999))}
    return st


def save_model(task, name, model, run):
    d = MODELS_DIR / task
    (d / "runs").mkdir(parents=True, exist_ok=True)
    fn = f"{slug(name)}.joblib"
    joblib.dump(model, d / fn, compress=3)
    run.update(file=fn, file_size_kb=round((d / fn).stat().st_size / 1024, 1), name=name)
    (d / "runs" / f"{slug(name)}.json").write_text(json.dumps(run, indent=2, default=float))
    print(f"  saved {task}/{fn}  ({run['file_size_kb']:.0f} KB on disk)")


def merge_predictions(task, col, values):
    """Keep one shared test_predictions file; add/replace one column."""
    p = RESULTS_DIR / task / "test_predictions.csv.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(p) if p.exists() else pd.DataFrame(index=range(len(values)))
    df[col] = values
    df.to_csv(p, index=False, compression="gzip")


# ================================================================================ regression
REG_MODELS = {
    "Linear Regression": dict(family="linear", scaler="none", extension=False,
                              build=lambda: LinearRegression(), params={}),
    "Ridge": dict(family="linear", scaler="standard", extension=False,
                  build=lambda: Ridge(alpha=10), params={"alpha": 10}),
    "Decision Tree": dict(family="tree", scaler="none", extension=False,
                          build=lambda: DecisionTreeRegressor(max_depth=12, min_samples_leaf=200, random_state=SEED),
                          params={"max_depth": 12, "min_samples_leaf": 200}),
    "AdaBoost": dict(family="boosting", scaler="none", extension=False,
                     build=lambda: AdaBoostRegressor(
                         estimator=DecisionTreeRegressor(max_depth=6, min_samples_leaf=50, random_state=SEED),
                         n_estimators=50, learning_rate=0.005, random_state=SEED),
                     params={"base_max_depth": 6, "n_estimators": 50, "learning_rate": 0.005}),
    "HistGB": dict(family="boosting", scaler="none", extension=True,
                   build=lambda: HistGradientBoostingRegressor(
                       early_stopping=True, n_iter_no_change=20, max_iter=600, random_state=SEED,
                       learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=10.0),
                   params={"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 50,
                           "l2_regularization": 10.0, "early_stopping": True}),
}


def load_split(task):
    cfg = TASKS[task]
    df = pd.read_csv(DATA_DIR / cfg["dataset"])
    sp = pd.read_csv(DATA_DIR / cfg["split"])
    assert len(sp) == len(df) and sp.row_index.is_unique
    dev = df.iloc[sp.loc[sp.split == "train", "row_index"].values].reset_index(drop=True)
    test = df.iloc[sp.loc[sp.split == "test", "row_index"].values].reset_index(drop=True)
    return dev, test


def train_regression(only=None):
    dev, test = load_split("regression")
    tgt = TASKS["regression"]["target"]
    Xd, yd, Xt, yt = dev.drop(columns=tgt), dev[tgt], test.drop(columns=tgt), test[tgt]
    assert tgt not in Xd.columns
    print(f"regression: dev {Xd.shape}, test {Xt.shape}")
    stats = train_stats(dev, INPUT_SCHEMAS["regression"])
    (MODELS_DIR / "regression").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "regression" / "train_stats.json").write_text(json.dumps(stats, indent=1))
    merge_predictions("regression", "y_true", yt.values)
    for name, cfg in REG_MODELS.items():
        if only and name != only:
            continue
        pipe = make_regression_pipeline(cfg["build"](), cfg["scaler"])
        t0 = time.perf_counter(); pipe.fit(Xd, yd); fit_s = time.perf_counter() - t0
        pred, inf = timed_predict(pipe.predict, Xt)
        mse = mean_squared_error(yt, pred)
        run = dict(task="regression", family=cfg["family"], extension=cfg["extension"], params=cfg["params"],
                   test={"MAE": mean_absolute_error(yt, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                         "R2": r2_score(yt, pred)},
                   train_time_s=fit_s, inference_ms_per_1000=inf, size_kb=size_kb(pipe), versions=VERSIONS)
        print(f"  {name:18s} RMSE={run['test']['RMSE']:.3f} MAE={run['test']['MAE']:.3f} R2={run['test']['R2']:.3f} "
              f"fit={fit_s:.1f}s")
        save_model("regression", name, pipe, run)
        merge_predictions("regression", f"pred_{slug(name)}", np.clip(pred, 0, None))
    if not only:     # reference baseline (mean predictor)
        dm = make_regression_pipeline(DummyRegressor(), "none").fit(Xd, yd)
        pred = dm.predict(Xt)
        mse = mean_squared_error(yt, pred)
        (MODELS_DIR / "regression" / "runs" / "dummy_baseline.json").write_text(json.dumps(
            {"name": "Dummy (mean)", "baseline": True, "test": {"MAE": mean_absolute_error(yt, pred), "MSE": mse,
                                                              "RMSE": float(np.sqrt(mse)), "R2": r2_score(yt, pred)}}))


# ================================================================================ classification
CLS_MODELS = {
    "LogisticRegression": dict(family="linear", extension=False, thr=0.72,
                               build=lambda: LogisticRegression(max_iter=3000, C=0.01, class_weight="balanced",
                                                                random_state=SEED),
                               params={"C": 0.01, "class_weight": "balanced"}),
    "DecisionTree": dict(family="tree", extension=False, thr=0.67,
                         build=lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, ccp_alpha=0.0,
                                                              class_weight="balanced", random_state=SEED),
                         params={"max_depth": 5, "min_samples_leaf": 100, "ccp_alpha": 0.0,
                                 "class_weight": "balanced"}),
    "AdaBoost": dict(family="boosting", extension=False, thr=0.30,
                     build=lambda: AdaBoostClassifier(
                         estimator=DecisionTreeClassifier(max_depth=3, random_state=SEED),
                         n_estimators=300, learning_rate=0.1, random_state=SEED),
                     params={"n_estimators": 300, "learning_rate": 0.1, "base_max_depth": 3}),
    "RandomForest": dict(family="bagging", extension=True, thr=0.64,
                         build=lambda: RandomForestClassifier(
                             n_estimators=200, min_samples_leaf=20, max_features="sqrt", max_depth=None,
                             class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
                         params={"n_estimators": 200, "min_samples_leaf": 20, "max_features": "sqrt",
                                 "class_weight": "balanced_subsample"}),
}


def cls_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": thr, "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "specificity": tn / (tn + fp), "f1": f1_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def train_classification(only=None):
    dev, test = load_split("classification")
    tgt = TASKS["classification"]["target"]
    ydv, yte = (dev[tgt] == "Negative").astype(int), (test[tgt] == "Negative").astype(int)
    Xd, Xt = dev.drop(columns=tgt), test.drop(columns=tgt)
    assert not [c for c in Xd.columns if "review" in c.lower()]
    print(f"classification: dev {Xd.shape} (Negative {ydv.mean():.3f}), test {Xt.shape}")
    dev_stats = dev.assign(estimated_delivery_days=dev.delivery_days - dev.delay_days)
    stats = train_stats(dev_stats, INPUT_SCHEMAS["classification"], extra_numeric=["delay_days"])
    (MODELS_DIR / "classification").mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "classification" / "train_stats.json").write_text(json.dumps(stats, indent=1))
    merge_predictions("classification", "y_true", yte.values)
    for name, cfg in CLS_MODELS.items():
        if only and name != only:
            continue
        pipe = build_classification_pipeline(cfg["build"]())
        t0 = time.perf_counter(); pipe.fit(Xd, ydv); fit_s = time.perf_counter() - t0
        proba, inf = timed_predict(lambda X: pipe.predict_proba(X)[:, 1], Xt, reps=3)
        run = dict(task="classification", family=cfg["family"], extension=cfg["extension"], params=cfg["params"],
                   threshold_f1_opt=cfg["thr"], test_thr_050=cls_metrics(yte, proba, 0.5),
                   test_thr_opt=cls_metrics(yte, proba, cfg["thr"]), train_time_s=fit_s,
                   inference_ms_per_1000=inf, size_kb=size_kb(pipe), versions=VERSIONS)
        print(f"  {name:20s} AUC={run['test_thr_050']['roc_auc']:.4f} F1@0.5={run['test_thr_050']['f1']:.3f} "
              f"F1@opt={run['test_thr_opt']['f1']:.3f} fit={fit_s:.1f}s")
        save_model("classification", name, pipe, run)
        merge_predictions("classification", f"proba_{slug(name)}", proba.round(5))


# ================================================================================ clustering
def segment_names_original(profile):
    """Name the 5-feature K-Means clusters from their profile (ids change with the seed, profiles do not)."""
    names, left = {}, list(profile.index)
    pick = lambda col, hi=True: (profile.loc[left, col].idxmax() if hi else profile.loc[left, col].idxmin())
    c = pick("frequency"); names[c] = "Repeat customers"; left.remove(c)
    c = pick("avg_items_per_order"); names[c] = "Large multi-item orders"; left.remove(c)
    c = pick("monetary"); names[c] = "Higher-value single-order customers"; left.remove(c)
    a, b = sorted(left, key=lambda i: profile.loc[i, "recency"])
    names[a] = "Recent low spenders"; names[b] = "Inactive low spenders"
    return {int(k): v for k, v in names.items()}


def segment_names_rfm(profile):
    names, left = {}, list(profile.index)
    c = profile.loc[left, "frequency"].idxmax(); names[c] = "Repeat customers"; left.remove(c)
    c = profile.loc[left, "recency"].idxmax(); names[c] = "Inactive customers"; left.remove(c)
    hi = profile.loc[left, "monetary"].idxmax(); names[hi] = "Recent high spenders"; left.remove(hi)
    names[left[0]] = "Recent low spenders"
    return {int(k): v for k, v in names.items()}


def clust_scores(X, labels, sample_idx):
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    return {"silhouette": float(silhouette_score(X[sample_idx], labels[sample_idx])),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels))}


def train_clustering():
    from scipy.cluster.hierarchy import linkage
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score

    df = pd.read_csv(DATA_DIR / TASKS["clustering"]["dataset"])
    feats = list(INPUT_SCHEMAS["clustering"])
    assert "customer_unique_id" not in feats
    X = df[feats]
    rng = np.random.RandomState(SEED)
    sil_idx = rng.choice(len(X), 10000, replace=False)           # fixed silhouette sample (shared by all models)
    outdir = RESULTS_DIR / "clustering"
    outdir.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "clustering" / "runs").mkdir(parents=True, exist_ok=True)
    stats = train_stats(df, INPUT_SCHEMAS["clustering"])
    (MODELS_DIR / "clustering" / "train_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"clustering: {X.shape}")

    specs = {
        "KMeans++ (5 features, IQR-capped)": dict(
            build=lambda: build_cluster_original(5), cols=feats, namer=segment_names_original, k=5,
            desc="IQR-capping of recency, monetary and freight -> StandardScaler -> K-Means++ (k=5)."),
        "KMeans++ (RFM, log-scaled)": dict(
            build=lambda: build_cluster_rfm(4), cols=["recency", "frequency", "monetary"], namer=segment_names_rfm, k=4,
            desc="Recency standardised; frequency and monetary log1p + standardised -> K-Means++ (k=4)."),
    }
    results = {}
    for name, sp in specs.items():
        pipe = sp["build"]()
        t0 = time.perf_counter(); pipe.fit(X[sp["cols"]]); fit_s = time.perf_counter() - t0
        labels = pipe.predict(X[sp["cols"]])
        Z = pipe[:-1].transform(X[sp["cols"]])
        Z = np.asarray(Z)
        prof = X[sp["cols"]].assign(cluster=labels).groupby("cluster").agg(["mean", "median"])
        prof_mean = X[sp["cols"]].assign(cluster=labels).groupby("cluster").mean()
        names = sp["namer"](prof_mean)
        share = pd.Series(labels).value_counts(normalize=True).sort_index()
        profile = prof_mean.round(2).assign(customers=pd.Series(labels).value_counts().sort_index(),
                                            share_pct=(100 * share).round(1),
                                            segment=[names[i] for i in prof_mean.index])
        profile.index.name = "cluster"
        profile.to_csv(outdir / f"profiles_{slug(name)}.csv")
        scores = clust_scores(Z, labels, sil_idx)
        pca = PCA(2, random_state=SEED).fit(Z)
        joblib.dump(pca, MODELS_DIR / "clustering" / f"pca2d_{slug(name)}.joblib")
        samp = rng.choice(len(X), 6000, replace=False)
        sc = pd.DataFrame(pca.transform(Z[samp]), columns=["pc1", "pc2"])
        sc["cluster"] = labels[samp]; sc["segment"] = [names[i] for i in labels[samp]]
        sc = pd.concat([sc, X.iloc[samp][sp["cols"]].reset_index(drop=True)], axis=1)
        sc.to_csv(outdir / f"scatter_{slug(name)}.csv", index=False)
        run = dict(task="clustering", family="kmeans", extension=False, params={"k": sp["k"], "init": "k-means++", "n_init": 10},
                   description=sp["desc"], input_columns=sp["cols"], segment_names={str(k): v for k, v in names.items()},
                   scores=scores, pca_explained_variance=pca.explained_variance_ratio_.round(4).tolist(),
                   n_iter=int(pipe["kmeans"].n_iter_), inertia=float(pipe["kmeans"].inertia_), train_time_s=fit_s,
                   size_kb=size_kb(pipe), versions=VERSIONS)
        print(f"  {name}: {scores} | segments {names}")
        save_model("clustering", name, pipe, run)
        results[name] = (pipe, labels, Z)
        (df[["customer_unique_id"]].assign(cluster=labels, segment=[names[i] for i in labels])
         .to_csv(outdir / f"customer_segments_{slug(name)}.csv.gz", index=False, compression="gzip"))

    # ---------------- choice of k (elbow + silhouette + Davies-Bouldin + Calinski-Harabasz), model A feature space
    pipeA, labelsA, ZA = results["KMeans++ (5 features, IQR-capped)"]
    rows = []
    for k in range(2, 9):
        km = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(ZA)
        rows.append({"k": k, "inertia": km.inertia_, **clust_scores(ZA, km.labels_, sil_idx)})
    pd.DataFrame(rows).to_csv(outdir / "k_selection.csv", index=False)

    # ---------------- E08: random vs K-Means++ initialisation, 20 runs each (single init per run, same data)
    rows = []
    for init in ["random", "k-means++"]:
        for seed in range(20):
            t0 = time.perf_counter()
            km = KMeans(5, init=init, n_init=1, random_state=seed).fit(ZA)
            rows.append({"init": init, "seed": seed, "inertia": km.inertia_, "n_iter": km.n_iter_,
                         "time_s": time.perf_counter() - t0})
    pd.DataFrame(rows).to_csv(outdir / "E08_init_comparison.csv", index=False)

    # ---------------- E09: K-Means++ vs hierarchical (and DBSCAN) on the SAME 5,000-customer sample / features
    S = ZA[rng.choice(len(ZA), 5000, replace=False)]
    sidx = np.arange(len(S))
    rows, labs = [], {}
    km = KMeans(5, init="k-means++", n_init=10, random_state=SEED).fit(S)
    labs["K-Means++"] = km.labels_
    for link in ["ward", "complete", "average", "single"]:
        labs[f"Agglomerative ({link})"] = AgglomerativeClustering(5, linkage=link).fit_predict(S)
    for eps in [0.3, 0.5, 0.8]:
        l = DBSCAN(eps=eps, min_samples=10).fit_predict(S)
        labs[f"DBSCAN (eps={eps})"] = l
    for name, l in labs.items():
        m = l >= 0
        n_cl = len(set(l[m]))
        if n_cl < 2:
            continue
        sc = clust_scores(S[m], l[m], np.arange(m.sum()))
        rows.append({"method": name, "clusters": n_cl, "noise_pct": 100 * (1 - m.mean()),
                     "largest_cluster_pct": 100 * pd.Series(l[m]).value_counts(normalize=True).iloc[0],
                     "ARI_vs_KMeans++": adjusted_rand_score(labs["K-Means++"], l), **sc})
    pd.DataFrame(rows).to_csv(outdir / "E09_same_sample_comparison.csv", index=False)
    Zl = linkage(S[:1500], "ward")
    np.save(outdir / "ward_linkage_1500.npy", Zl)
    print("  clustering experiments saved.")


# ================================================================================ finalize
def finalize():
    # ---- regression
    d = MODELS_DIR / "regression"
    runs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (d / "runs").glob("*.json")}
    summ = pd.read_csv(ROOT / "results" / "regression" / "summary_models.csv").set_index("Model")
    models = {}
    for name in REG_MODELS:
        r = runs[name]
        models[name] = {**{k: r[k] for k in ["file", "family", "extension", "params", "train_time_s",
                                             "inference_ms_per_1000", "size_kb", "file_size_kb"]},
                        "test": r["test"], "cv": {"RMSE": float(summ.loc[name, "CV_RMSE"]),
                                                  "R2": float(summ.loc[name, "CV_R2"])}}
    sel = min(models, key=lambda n: models[n]["cv"]["RMSE"])
    meta = {"task": "regression", "title": TASKS["regression"]["title"], "target": "delivery_days",
            "selected_model": sel, "selection_rule": "lowest 5-fold CV RMSE on the development set (test set untouched)",
            "baseline_test": runs["Dummy (mean)"]["test"], "models": models,
            "train_stats": json.loads((d / "train_stats.json").read_text()),
            "preprocessing": {"feature_set": "plus (engineered)", "outliers": "retained (E02)", "scaling": "none (Ridge: standard)",
                              "pca": "not used (E05)", "missing_values": "app imputes with training medians; trees/linear see complete data"},
            "seed": SEED, "cv": "KFold(5, shuffle=True, random_state=42)", "versions": VERSIONS}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("regression selected:", sel)

    # ---- classification
    d = MODELS_DIR / "classification"
    runs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (d / "runs").glob("*.json")}
    sv = pd.read_csv(ROOT / "results" / "classification" / "tables" / "model_selection_validation.csv").set_index("model")
    models = {}
    for name in CLS_MODELS:
        r = runs[name]
        models[name] = {**{k: r[k] for k in ["file", "family", "extension", "params", "threshold_f1_opt",
                                             "train_time_s", "inference_ms_per_1000", "size_kb", "file_size_kb"]},
                        "test_thr_050": r["test_thr_050"], "test_thr_opt": r["test_thr_opt"],
                        "cv": {"roc_auc": float(sv.loc[name, "cv_roc_auc"]), "roc_auc_std": float(sv.loc[name, "cv_roc_auc_std"])}}
    sel = max(models, key=lambda n: models[n]["cv"]["roc_auc"])
    meta = {"task": "classification", "title": TASKS["classification"]["title"], "target": "satisfaction_binary",
            "positive_class": "Negative (1) = unhappy customer", "selected_model": sel,
            "selection_rule": "highest 5-fold stratified CV ROC-AUC on the development set (test set untouched)",
            "prediction_time": "after delivery, before the review is written", "models": models,
            "train_stats": json.loads((d / "train_stats.json").read_text()),
            "preprocessing": {"missing_values": "median / most frequent (E01)", "outliers": "retained (E02)",
                              "scaling": "StandardScaler (E03)", "features": "original (E04)", "pca": "not used (E05)"},
            "seed": SEED, "cv": "StratifiedKFold(5, shuffle=True, random_state=42)", "versions": VERSIONS}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("classification selected:", sel)

    # ---- clustering
    d = MODELS_DIR / "clustering"
    runs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (d / "runs").glob("*.json")}
    models = {n: {k: v for k, v in r.items() if k not in ("task", "name", "versions")} for n, r in runs.items()}
    meta = {"task": "clustering", "title": TASKS["clustering"]["title"], "selected_model": "KMeans++ (5 features, IQR-capped)",
            "selection_rule": "5 behavioural features (incl. freight and basket size) give more actionable segments; "
                              "scores of models in different feature spaces are not directly comparable",
            "models": models, "train_stats": json.loads((d / "train_stats.json").read_text()),
            "seed": SEED, "versions": VERSIONS}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("clustering selected:", meta["selected_model"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["regression", "classification", "clustering", "finalize", "all"])
    ap.add_argument("--only", default=None, help="train a single model of the stage (by name)")
    a = ap.parse_args()
    if a.stage in ("regression", "all"):
        train_regression(a.only)
    if a.stage in ("classification", "all"):
        train_classification(a.only)
    if a.stage in ("clustering", "all"):
        train_clustering()
    if a.stage in ("finalize", "all"):
        finalize()

#!/usr/bin/env python
"""Re-runs the classification preprocessing experiments E01-E05 (one factor at a time, identical stratified folds,
two fixed probe models) and writes a tidy table: results/classification/E01_E05_tidy.csv
Same protocol as Classification/classification.ipynb (sections 4-5)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression                       # noqa: E402
from sklearn.metrics import make_scorer, recall_score                      # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate         # noqa: E402
from sklearn.tree import DecisionTreeClassifier                            # noqa: E402

from ecommerce_ml.config import DATA_DIR, SEED                             # noqa: E402
from ecommerce_ml.pipelines import build_classification_pipeline           # noqa: E402

df = pd.read_csv(DATA_DIR / "classification_dataset.csv")
sp = pd.read_csv(DATA_DIR / "classification_split_indices.csv")
dev = df.iloc[sp.loc[sp.split == "train", "row_index"].values].reset_index(drop=True)
y = (dev.satisfaction_binary == "Negative").astype(int)
X = dev.drop(columns="satisfaction_binary")
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
SC = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1", "recall": "recall", "precision": "precision",
      "specificity": make_scorer(lambda a, b: recall_score(a, b, pos_label=0))}
PROBES = {"LogReg": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
          "DecTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=SEED)}
BASE = dict(impute="median", outlier="none", scaling="standard", features="original", select_k=None, pca=None)
EXPS = {
    "E01 missing values": {"median": {}, "mean": {"impute": "mean"}, "knn(k=5)": {"impute": "knn"}},
    "E02 outliers": {"keep outliers": {}, "IQR cap (1.5)": {"outlier": "iqr"}},
    "E03 scaling": {"standard": {}, "none": {"scaling": "none"}, "minmax": {"scaling": "minmax"}},
    "E04 features": {"original": {}, "engineered": {"features": "engineered"},
                     "original + SelectK(15)": {"select_k": 15},
                     "engineered + SelectK(20)": {"features": "engineered", "select_k": 20}},
    "E05 PCA": {"no PCA": {}, "PCA 95%": {"pca": 0.95}, "PCA 99%": {"pca": 0.99}},
}
rows = []
for exp, variants in EXPS.items():
    for vname, over in variants.items():
        for mname, clf in PROBES.items():
            r = cross_validate(build_classification_pipeline(clf, **{**BASE, **over}), X, y, cv=skf, scoring=SC, n_jobs=1)
            rows.append({"experiment": exp, "variant": vname, "model": mname,
                         **{m: r[f"test_{m}"].mean() for m in SC}, "roc_auc_std": r["test_roc_auc"].std(),
                         "fit_time_s": r["fit_time"].mean()})
            print(exp, vname, mname, round(rows[-1]["roc_auc"], 4), flush=True)
out = ROOT / "results" / "classification" / "E01_E05_tidy.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)

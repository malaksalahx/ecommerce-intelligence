"""Drift monitoring helpers (PSI, KS, status rules) - from the bonus drift-monitoring package, reused by the app."""
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
EPS = 1e-4
PSI_AMBER, PSI_RED = 0.10, 0.25                      # conventional PSI rules of thumb
def is_continuous(s): return pd.api.types.is_numeric_dtype(s) and s.nunique() > 20
def bin_edges(ref, nb=10):
    q = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, nb + 1))); q[0], q[-1] = -np.inf, np.inf; return q
def _psi(r, c):
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None); return float(np.sum((c - r) * np.log(c / r)))
def psi_continuous(ref, cur, edges):
    r = np.histogram(ref.dropna(), edges)[0] / max(ref.notna().sum(), 1); c = np.histogram(cur.dropna(), edges)[0] / max(cur.notna().sum(), 1); return _psi(r, c)
def psi_categorical(ref, cur):
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique())); r = ref.value_counts(normalize=True).reindex(cats).fillna(0).values; c = cur.value_counts(normalize=True).reindex(cats).fillna(0).values; return _psi(r, c)
def feature_drift(ref_df, cur_df, features):
    """one row per feature: PSI (and KS statistic for continuous features) of cur vs ref"""
    rows = []
    for f in features:
        if is_continuous(ref_df[f]):
            e = bin_edges(ref_df[f]); rows.append({"feature": f, "type": "continuous", "psi": psi_continuous(ref_df[f], cur_df[f], e), "ks": float(ks_2samp(ref_df[f].dropna(), cur_df[f].dropna()).statistic)})
        else: rows.append({"feature": f, "type": "categorical", "psi": psi_categorical(ref_df[f], cur_df[f]), "ks": np.nan})
    return pd.DataFrame(rows)
def status(psi): return "red" if psi >= PSI_RED else ("amber" if psi >= PSI_AMBER else "green")
